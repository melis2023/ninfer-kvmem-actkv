#include "serve/model_registry.h"

#include <algorithm>
#include <exception>
#include <stdexcept>
#include <utility>

namespace ninfer::serve {
namespace {

using Clock = std::chrono::steady_clock;

// Events kept for GET /models/sse subscribers that fall behind.
constexpr std::size_t kKeptEvents = 256;

} // namespace

const char* model_state_name(ModelState state) noexcept {
    switch (state) {
    case ModelState::Unloaded:
        return "unloaded";
    case ModelState::Loading:
        return "loading";
    case ModelState::Loaded:
        return "loaded";
    case ModelState::Sleeping:
        return "sleeping";
    case ModelState::Unloading:
        return "unloading";
    }
    return "unloaded";
}

void EngineModelService::suspend() {
    try {
        (void)service_->suspend(true);
    } catch (const RequestError& error) {
        if (error.kind() == RequestErrorKind::Overloaded) { throw ModelBusy(error.what()); }
        throw;
    }
}

ModelRegistry::ModelRegistry(std::vector<ModelDefinition> models, RegistryPolicy policy,
                             ModelServiceFactory factory, bool router, SleepFailure sleep_failure)
    : policy_(policy), factory_(std::move(factory)), sleep_failure_(std::move(sleep_failure)),
      router_(router) {
    if (models.empty()) { throw std::invalid_argument("a server needs at least one model"); }
    const std::string model = models.front().id;
    for (ModelDefinition& definition : models) {
        if (!router && models_.size() != 0 && definition.copy_of != model) {
            throw std::invalid_argument("single-model mode serves one model and its copies");
        }
        models_.push_back(Slot{.definition = std::move(definition)});
    }
    for (std::size_t index = 0; index < models_.size(); ++index) {
        const std::string& copied = models_[index].definition.copy_of;
        if (copied.empty()) { continue; }
        const auto first = std::find_if(models_.begin(), models_.end(), [&](const Slot& slot) {
            return slot.definition.id == copied && slot.definition.copy_of.empty();
        });
        if (first == models_.end()) {
            throw std::invalid_argument("no model '" + copied + "' to be a copy of");
        }
        if (first->copies.empty()) {
            first->copies.push_back(static_cast<std::size_t>(first - models_.begin()));
        }
        first->copies.push_back(index);
    }
    // A router also watches for models whose Engine failed, which it unloads.
    if (router_ || policy_.sleep_idle.count() > 0 || policy_.unload_idle.count() > 0) {
        idle_thread_ = std::thread([this] { idle_loop(); });
    }
}

ModelRegistry::~ModelRegistry() {
    stop();
    if (idle_thread_.joinable()) { idle_thread_.join(); }
    std::unique_lock lock(mutex_);
    for (Slot& slot : models_) {
        std::unique_ptr<ModelService> service = std::move(slot.service);
        lock.unlock();
        service.reset();
        lock.lock();
    }
}

void ModelRegistry::stop() noexcept {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
    }
    changed_.notify_all();
}

std::optional<std::size_t> ModelRegistry::find_locked(std::string_view model) const {
    if (model.empty()) {
        if (!router_ || models_.size() == 1) { return 0; }
        // The most recently used loaded model serves a request that names none.
        std::optional<std::size_t> best;
        for (std::size_t index = 0; index < models_.size(); ++index) {
            const Slot& slot = models_[index];
            if (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping) {
                continue;
            }
            if (!best || slot.last_used > models_[*best].last_used) { best = index; }
        }
        return best;
    }
    for (std::size_t index = 0; index < models_.size(); ++index) {
        const ModelDefinition& definition = models_[index].definition;
        if (definition.id == model ||
            std::find(definition.aliases.begin(), definition.aliases.end(), model) !=
                definition.aliases.end()) {
            return index;
        }
    }
    return std::nullopt;
}

std::size_t ModelRegistry::require_locked(std::string_view model) const {
    const auto index = find_locked(model);
    if (!index) {
        if (model.empty()) {
            throw ModelUnknown("the request names no model and none is loaded; set \"model\"");
        }
        throw ModelUnknown("model '" + std::string(model) + "' not found");
    }
    return *index;
}

std::size_t ModelRegistry::copy_locked(std::size_t index,
                                       const std::vector<PrefixMark>& marks) const {
    const std::vector<std::size_t>& slots = models_[index].copies;
    if (slots.empty()) { return index; }
    std::vector<CopyLoad> loads;
    loads.reserve(slots.size());
    for (const std::size_t slot_index : slots) {
        const Slot& slot  = models_[slot_index];
        const bool loaded = slot.state == ModelState::Loaded && !slot.service->failed();
        loads.push_back({.available   = loaded,
                         .running     = slot.requests,
                         .capacity    = std::max(1U, slot.definition.options.max_concurrency),
                         .known_bytes = slot.homes.known_bytes(marks)});
    }
    const std::size_t chosen = choose_copy(loads, marks.empty() ? 0 : marks.back().bytes);
    if (chosen < slots.size()) { return slots[chosen]; }
    // None is loaded: one that is asleep or on its way, the first otherwise.
    for (const std::size_t slot_index : slots) {
        const Slot& slot = models_[slot_index];
        if (slot.state == ModelState::Loading ||
            (slot.state == ModelState::Sleeping && !slot.held)) {
            return slot_index;
        }
    }
    return index;
}

void ModelRegistry::forget_conversations(const Lease& lease) {
    const std::lock_guard lock(mutex_);
    models_[lease.index_].homes.clear();
}

bool ModelRegistry::has_copies(std::string_view model) const {
    std::lock_guard lock(mutex_);
    const auto index = find_locked(model);
    return index && !models_[*index].copies.empty();
}

std::optional<std::string> ModelRegistry::resolve(std::string_view model) const {
    std::lock_guard lock(mutex_);
    const auto index = find_locked(model);
    if (!index) { return std::nullopt; }
    return models_[*index].definition.id;
}

std::size_t ModelRegistry::loaded_count_locked() const {
    return static_cast<std::size_t>(
        std::count_if(models_.begin(), models_.end(), [](const Slot& s) {
            return s.state == ModelState::Loaded || s.state == ModelState::Loading;
        }));
}

void ModelRegistry::publish_locked(std::size_t index) {
    const Slot& slot = models_[index];
    events_.push_back(ModelEvent{.model  = slot.definition.id,
                                 .state  = slot.state,
                                 .failed = slot.failed,
                                 .error  = slot.last_error});
    while (events_.size() > kKeptEvents) {
        events_.pop_front();
        ++first_event_;
    }
    changed_.notify_all();
}

void ModelRegistry::put_to_sleep_locked(std::unique_lock<std::mutex>& lock, std::size_t index) {
    Slot& slot                  = models_[index];
    ModelService* const service = slot.service.get();
    slot.state                  = ModelState::Unloading;
    publish_locked(index);
    lock.unlock();
    std::exception_ptr failure;
    try {
        service->suspend();
    } catch (...) { failure = std::current_exception(); }
    lock.lock();
    if (failure) {
        // Still resident: a request may have arrived in between. It stays loaded.
        slot.state = ModelState::Loaded;
        publish_locked(index);
        std::rethrow_exception(failure);
    }
    slot.state    = ModelState::Sleeping;
    slot.draining = false;
    publish_locked(index);
}

ModelRegistry::Sleep ModelRegistry::try_sleep_locked(std::unique_lock<std::mutex>& lock,
                                                     std::size_t index) {
    std::string error = "unknown error";
    try {
        put_to_sleep_locked(lock, index);
        return Sleep::Done;
    } catch (const ModelBusy&) {
        return Sleep::Busy;
    } catch (const std::exception& failure) { error = failure.what(); } catch (...) {
    }
    if (sleep_failure_) { sleep_failure_(models_[index].definition.id, error); }
    return Sleep::Failed;
}

bool ModelRegistry::retire_locked(std::unique_lock<std::mutex>& lock, std::size_t index) {
    switch (try_sleep_locked(lock, index)) {
    case Sleep::Done:
        return true;
    case Sleep::Busy:
        return false;
    case Sleep::Failed:
        break;
    }
    unload_locked(lock, index);
    return true;
}

void ModelRegistry::unload_locked(std::unique_lock<std::mutex>& lock, std::size_t index) {
    Slot& slot = models_[index];
    slot.state = ModelState::Unloading;
    publish_locked(index);
    std::unique_ptr<ModelService> service = std::move(slot.service);
    lock.unlock();
    // Destroying the service stops its Engine, which saves what it persists, and frees the model's
    // device and host memory.
    service.reset();
    lock.lock();
    slot.homes.clear();
    slot.state    = ModelState::Unloaded;
    slot.draining = false;
    publish_locked(index);
}

bool ModelRegistry::wait_locked(std::unique_lock<std::mutex>& lock, const Waiting& waiting,
                                Clock::time_point wake) {
    if (waiting.cancelled != nullptr && *waiting.cancelled) {
        wake = std::min(wake, Clock::now() + policy_.client_poll);
    }
    return changed_.wait_until(lock, std::min(wake, waiting.deadline)) !=
               std::cv_status::timeout ||
           Clock::now() < waiting.deadline;
}

bool ModelRegistry::make_room_locked(std::unique_lock<std::mutex>& lock, std::size_t keep,
                                     const Waiting& waiting) {
    const Clock::time_point deadline  = waiting.deadline;
    const Clock::time_point switch_at = Clock::now() + policy_.switch_after;
    // The model this request drained, which it gives back should it stop waiting.
    std::optional<std::size_t> drained;
    const auto give_up = [&] {
        if (drained) {
            if (models_[*drained].draining) {
                models_[*drained].draining = false;
                publish_locked(*drained);
            }
            reserved_.reset();
            changed_.notify_all();
        }
        return false;
    };
    for (;;) {
        if (stopping_ || waiting.gone()) { return give_up(); }
        // Another request for the same model got there first: the caller waits for its load.
        const ModelState wanted = models_[keep].state;
        if (wanted == ModelState::Loading || wanted == ModelState::Loaded) {
            if (reserved_ == keep) { reserved_.reset(); }
            return true;
        }
        // The room a drained model leaves belongs to the model it was drained for: another
        // request waits until that one has taken it.
        if (reserved_ && *reserved_ != keep) {
            if (!wait_locked(lock, waiting, deadline)) { return give_up(); }
            continue;
        }
        if (policy_.models_max == 0 || loaded_count_locked() < policy_.models_max) {
            if (reserved_) {
                reserved_.reset();
                changed_.notify_all();
            }
            return true;
        }
        std::optional<std::size_t> victim;
        for (std::size_t index = 0; index < models_.size(); ++index) {
            const Slot& slot = models_[index];
            if (index == keep || slot.state != ModelState::Loaded || slot.leases != 0) { continue; }
            if (!victim || slot.last_used < models_[*victim].last_used) { victim = index; }
        }
        if (victim) {
            if (!models_[*victim].service->suspendable()) {
                unload_locked(lock, *victim);
            } else if (!retire_locked(lock, *victim) &&
                       !wait_locked(lock, waiting,
                                    Clock::now() + std::chrono::milliseconds(50))) {
                // Its Engine still settled the request that had just let go of it.
                return give_up();
            }
            continue;
        }
        // Every loaded model is busy. Past switch_after, drain the least recently used one loaded
        // for hold_min, unless one drains already; until then wait for a lease to end.
        const Clock::time_point now = Clock::now();
        Clock::time_point wake      = deadline;
        if (policy_.switch_after.count() > 0 && !reserved_) {
            if (now >= switch_at) {
                std::optional<std::size_t> busy;
                Clock::time_point held_until = deadline;
                for (std::size_t index = 0; index < models_.size(); ++index) {
                    const Slot& slot = models_[index];
                    if (index == keep || slot.state != ModelState::Loaded) { continue; }
                    const Clock::time_point free_at = slot.loaded_at + policy_.hold_min;
                    if (free_at > now) {
                        held_until = std::min(held_until, free_at);
                        continue;
                    }
                    if (!busy || slot.last_used < models_[*busy].last_used) { busy = index; }
                }
                if (busy) {
                    models_[*busy].draining = true;
                    drained                 = busy;
                    reserved_               = keep;
                    publish_locked(*busy);
                    continue;
                }
                wake = held_until;
            } else {
                wake = std::min(deadline, switch_at);
            }
        }
        if (!wait_locked(lock, waiting, wake)) { return give_up(); }
    }
}

void ModelRegistry::make_loaded_locked(std::unique_lock<std::mutex>& lock, std::size_t index,
                                       const std::function<bool()>& cancelled) {
    const Waiting waiting{.deadline  = Clock::now() + policy_.room_timeout,
                          .cancelled = &cancelled};
    // The attempts over before this request came. A later one that fails answers it too; only a
    // request that comes after the failure loads the model again.
    const std::uint64_t before =
        models_[index].attempts - (models_[index].state == ModelState::Loading ? 1 : 0);
    const auto load_error = [this, index] {
        return ModelLoadFailed("model '" + models_[index].definition.id +
                               "' failed to load: " + models_[index].last_error);
    };
    for (;;) {
        Slot& slot = models_[index];
        if (stopping_) { throw ModelLoadFailed("the server is stopping"); }
        if (slot.state == ModelState::Loaded) { return; }
        if (slot.failed_attempt > before) { throw load_error(); }
        if (waiting.gone()) { throw ModelWaitCancelled("the client left"); }
        if (slot.state == ModelState::Loading || slot.state == ModelState::Unloading) {
            if (!wait_locked(lock, waiting, waiting.deadline)) {
                throw ModelLoadFailed("model '" + slot.definition.id + "' did not become ready");
            }
            continue;
        }
        const bool waking = slot.state == ModelState::Sleeping;
        if (!make_room_locked(lock, index, waiting)) {
            if (waiting.gone()) { throw ModelWaitCancelled("the client left"); }
            throw ModelLoadFailed("no room to load model '" + slot.definition.id +
                                  "': every loaded model is busy");
        }
        if (slot.state != ModelState::Unloaded && slot.state != ModelState::Sleeping) { continue; }
        // Another request's load came and failed while this one waited for room.
        if (slot.failed_attempt > before) { continue; }
        const std::uint64_t attempt = ++slot.attempts;
        slot.state                  = ModelState::Loading;
        publish_locked(index);
        ModelService* const sleeping     = waking ? slot.service.get() : nullptr;
        const ModelDefinition definition = slot.definition;
        lock.unlock();
        std::unique_ptr<ModelService> created;
        std::exception_ptr failure;
        try {
            if (sleeping != nullptr) {
                sleeping->resume();
            } else {
                created = factory_(definition);
            }
        } catch (...) { failure = std::current_exception(); }
        lock.lock();
        Slot& done = models_[index];
        if (failure) {
            done.state          = waking ? ModelState::Sleeping : ModelState::Unloaded;
            done.failed         = true;
            done.failed_attempt = attempt;
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception& error) { done.last_error = error.what(); } catch (...) {
                done.last_error = "unknown error";
            }
            publish_locked(index);
            throw load_error();
        }
        if (created) { done.service = std::move(created); }
        done.state  = ModelState::Loaded;
        done.failed = false;
        done.last_error.clear();
        done.last_used = done.loaded_at = Clock::now();
        publish_locked(index);
        return;
    }
}

ModelRegistry::Lease ModelRegistry::acquire(std::string_view model, std::optional<bool> autoload,
                                            const std::vector<PrefixMark>& marks,
                                            const std::function<bool()>& cancelled) {
    std::unique_lock lock(mutex_);
    const std::size_t index = copy_locked(require_locked(model), marks);
    Slot& slot              = models_[index];
    if (slot.state == ModelState::Sleeping && slot.held) {
        throw ModelNotLoaded("model '" + slot.definition.id + "' is suspended");
    }
    if (slot.state == ModelState::Loaded && slot.draining) {
        // It makes way for a waiting model first, then loads again for this request.
        const Waiting waiting{.deadline  = Clock::now() + policy_.room_timeout,
                              .cancelled = &cancelled};
        while (slot.state == ModelState::Loaded && slot.draining) {
            if (stopping_) { throw ModelLoadFailed("the server is stopping"); }
            if (waiting.gone()) { throw ModelWaitCancelled("the client left"); }
            if (!wait_locked(lock, waiting, waiting.deadline)) {
                throw ModelLoadFailed("model '" + slot.definition.id +
                                      "' is making way for another model");
            }
        }
    }
    if (slot.state != ModelState::Loaded) {
        if (!autoload.value_or(policy_.autoload)) {
            throw ModelNotLoaded("model '" + slot.definition.id + "' is " +
                                 model_state_name(slot.state) + " and autoload is off");
        }
        make_loaded_locked(lock, index, cancelled);
    }
    Slot& ready = models_[index];
    ++ready.leases;
    ++ready.requests;
    ready.last_used = Clock::now();
    ready.homes.record(marks);
    return Lease(*this, index, true);
}

void ModelRegistry::release(std::size_t index, bool use) noexcept {
    {
        std::lock_guard lock(mutex_);
        Slot& slot = models_[index];
        if (slot.leases != 0) { --slot.leases; }
        if (use) {
            if (slot.requests != 0) { --slot.requests; }
            slot.last_used = Clock::now();
            slot.sleepless = false;
        }
    }
    changed_.notify_all();
}

std::optional<ModelRegistry::Lease> ModelRegistry::observe(std::string_view model) {
    std::lock_guard lock(mutex_);
    const std::size_t index = require_locked(model);
    Slot& slot              = models_[index];
    if (slot.state != ModelState::Loaded && slot.state != ModelState::Sleeping) {
        return std::nullopt;
    }
    ++slot.leases;
    return Lease(*this, index, false);
}

void ModelRegistry::load(std::string_view model) {
    std::unique_lock lock(mutex_);
    const std::size_t index = require_locked(model);
    models_[index].held     = false;
    make_loaded_locked(lock, index);
}

void ModelRegistry::unload(std::string_view model) {
    std::unique_lock lock(mutex_);
    const std::size_t index = require_locked(model);
    for (;;) {
        Slot& slot = models_[index];
        if (slot.state == ModelState::Unloaded) { return; }
        if (slot.state == ModelState::Loading || slot.state == ModelState::Unloading ||
            slot.leases != 0) {
            changed_.wait(lock);
            continue;
        }
        unload_locked(lock, index);
        return;
    }
}

void ModelRegistry::sleep(std::string_view model, bool hold, bool wait) {
    std::unique_lock lock(mutex_);
    const std::size_t index = require_locked(model);
    for (;;) {
        Slot& slot = models_[index];
        if (slot.state == ModelState::Sleeping || slot.state == ModelState::Unloaded) {
            slot.held = hold;
            publish_locked(index);
            return;
        }
        if (slot.state != ModelState::Loaded || slot.leases != 0) {
            if (!wait) { throw ModelBusy("model '" + slot.definition.id + "' is in use"); }
            changed_.wait(lock);
            continue;
        }
        if (!slot.service->suspendable()) {
            throw ModelNotLoaded("model '" + slot.definition.id +
                                 "' was not started with --model-suspend");
        }
        put_to_sleep_locked(lock, index);
        models_[index].held = hold;
        return;
    }
}

ModelStatusSnapshot ModelRegistry::snapshot_locked(const Slot& slot) const {
    return ModelStatusSnapshot{.id         = slot.definition.id,
                               .aliases    = slot.definition.aliases,
                               .state      = slot.state,
                               .arguments  = slot.definition.arguments,
                               .failed     = slot.failed,
                               .last_error = slot.last_error,
                               .leases     = slot.leases,
                               .last_used  = slot.last_used,
                               .held       = slot.held,
                               .draining   = slot.draining,
                               .copy_of    = slot.definition.copy_of,
                               .max_context = slot.definition.options.max_context};
}

std::vector<ModelStatusSnapshot> ModelRegistry::status() const {
    std::lock_guard lock(mutex_);
    std::vector<ModelStatusSnapshot> out;
    out.reserve(models_.size());
    for (const Slot& slot : models_) { out.push_back(snapshot_locked(slot)); }
    return out;
}

std::optional<ModelStatusSnapshot> ModelRegistry::status(std::string_view model) const {
    std::lock_guard lock(mutex_);
    const auto index = find_locked(model);
    if (!index) { return std::nullopt; }
    return snapshot_locked(models_[*index]);
}

std::uint64_t ModelRegistry::events(std::uint64_t cursor, std::chrono::milliseconds wait,
                                    std::vector<ModelEvent>& out) {
    std::unique_lock lock(mutex_);
    const auto next = [&] { return first_event_ + events_.size(); };
    if (cursor == 0) { cursor = next(); }
    if (cursor >= next() && !stopping_) {
        changed_.wait_for(lock, wait, [&] { return stopping_ || cursor < next(); });
    }
    if (cursor < first_event_) { cursor = first_event_; }
    for (std::uint64_t position = cursor; position < next(); ++position) {
        out.push_back(events_[static_cast<std::size_t>(position - first_event_)]);
    }
    return next();
}

void ModelRegistry::for_each_service(
    const std::function<void(const std::string&, GenerationService&)>& visit) {
    std::lock_guard lock(mutex_);
    for (Slot& slot : models_) {
        if (slot.service) { visit(slot.definition.id, slot.service->service()); }
    }
}

void ModelRegistry::load_startup_models() {
    std::vector<std::string> startup;
    {
        std::lock_guard lock(mutex_);
        for (const Slot& slot : models_) {
            if (!router_ || slot.definition.load_on_startup) {
                startup.push_back(slot.definition.id);
            }
        }
    }
    for (const std::string& id : startup) { load(id); }
}

void ModelRegistry::idle_loop() {
    std::unique_lock lock(mutex_);
    while (!stopping_) {
        changed_.wait_for(lock, std::chrono::seconds(1));
        if (stopping_) { break; }
        const Clock::time_point now = Clock::now();
        for (std::size_t index = 0; index < models_.size(); ++index) {
            Slot& slot = models_[index];
            if (slot.leases != 0) { continue; }
            const auto idle = now - slot.last_used;
            try {
                if (router_ && slot.state == ModelState::Loaded && slot.service->failed()) {
                    slot.failed = true;
                    slot.last_error =
                        "the model's Engine failed; it loads again on the next request";
                    unload_locked(lock, index);
                } else if (slot.state == ModelState::Loaded && policy_.sleep_idle.count() > 0 &&
                           idle >= policy_.sleep_idle && slot.service->suspendable() &&
                           !slot.sleepless) {
                    slot.sleepless = try_sleep_locked(lock, index) == Sleep::Failed;
                } else if ((slot.state == ModelState::Loaded ||
                            (slot.state == ModelState::Sleeping && !slot.held)) &&
                           policy_.unload_idle.count() > 0 && idle >= policy_.unload_idle) {
                    unload_locked(lock, index);
                }
            } catch (...) {
                // A busy model stays as it is; the next pass looks again.
            }
        }
    }
}

ModelRegistry::Lease::Lease(ModelRegistry& owner, std::size_t index, bool use) noexcept
    : owner_(&owner), index_(index), use_(use) {}

ModelRegistry::Lease::~Lease() {
    if (owner_ != nullptr) { owner_->release(index_, use_); }
}

ModelRegistry::Lease::Lease(Lease&& other) noexcept
    : owner_(std::exchange(other.owner_, nullptr)), index_(other.index_), use_(other.use_) {}

ModelRegistry::Lease& ModelRegistry::Lease::operator=(Lease&& other) noexcept {
    if (this != &other) {
        if (owner_ != nullptr) { owner_->release(index_, use_); }
        owner_ = std::exchange(other.owner_, nullptr);
        index_ = other.index_;
        use_   = other.use_;
    }
    return *this;
}

GenerationService& ModelRegistry::Lease::service() const {
    if (owner_ == nullptr) { throw std::logic_error("empty model lease"); }
    // The lease keeps the slot loaded, so its service lives as long as the lease does.
    return owner_->models_[index_].service->service();
}

const std::string& ModelRegistry::Lease::model() const {
    if (owner_ == nullptr) { throw std::logic_error("empty model lease"); }
    const ModelDefinition& definition = owner_->models_[index_].definition;
    return definition.copy_of.empty() ? definition.id : definition.copy_of;
}

const std::string& ModelRegistry::Lease::instance() const {
    if (owner_ == nullptr) { throw std::logic_error("empty model lease"); }
    return owner_->models_[index_].definition.id;
}

} // namespace ninfer::serve

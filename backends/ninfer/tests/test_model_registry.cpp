// The router's model lifecycle and catalog, without an Engine: a fake service records what the
// registry asks of it. Covered: resolving ids and aliases, autoload, making room under models_max
// by putting the least recently used idle model to sleep (or unloading it when it cannot sleep),
// waking a sleeping model, leases holding a model in place, a busy model making way for a waiting
// one after the switch delay and not before its hold time, idle sleep, explicit load/unload/sleep,
// a failed load answering all that waited for it, a client that leaves, a sleep that fails for
// good, the event stream, the preset/models-directory catalog with its option precedence and the
// n-gram tables beside the models, and the choice
// between a model's copies: a conversation returns to the copy that read it, new ones spread out,
// and a busy or failed copy is passed over.

#include "product/launch_config/launch_config.h"
#include "serve/model_catalog.h"
#include "serve/model_registry.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace ninfer::serve;

int failures = 0;

void expect(bool condition, const std::string& label) {
    if (condition) { return; }
    std::cerr << "expectation failed: " << label << '\n';
    ++failures;
}

struct Journal {
    std::vector<std::string> calls;
    std::map<std::string, int> alive;
    // Read by the registry's idle thread: entries exist before a service is loaded.
    std::map<std::string, std::atomic<bool>> failing;
    // The models whose suspend fails: as busy this many times, or for good when negative.
    std::map<std::string, int> sleepless;
};

class FakeService final : public ModelService {
public:
    FakeService(std::string id, bool suspendable, Journal& journal)
        : id_(std::move(id)), suspendable_(suspendable), journal_(journal) {
        journal_.calls.push_back("load " + id_);
        ++journal_.alive[id_];
    }

    ~FakeService() override {
        journal_.calls.push_back("unload " + id_);
        --journal_.alive[id_];
    }

    GenerationService& service() override { throw std::logic_error("fake service"); }

    bool suspendable() const override { return suspendable_; }

    void suspend() override {
        if (const auto found = journal_.sleepless.find(id_); found != journal_.sleepless.end()) {
            if (found->second < 0) { throw std::runtime_error("no memory for the snapshot"); }
            if (found->second-- > 0) { throw ModelBusy("still settling"); }
        }
        journal_.calls.push_back("sleep " + id_);
    }

    void resume() override { journal_.calls.push_back("wake " + id_); }

    bool failed() const override {
        const auto found = journal_.failing.find(id_);
        return found != journal_.failing.end() && found->second.load();
    }

private:
    std::string id_;
    bool suspendable_;
    Journal& journal_;
};

ModelDefinition model(std::string id, std::vector<std::string> aliases = {}) {
    ModelDefinition out;
    out.id      = std::move(id);
    out.aliases = std::move(aliases);
    return out;
}

ModelServiceFactory factory(Journal& journal, std::vector<std::string> non_suspendable = {}) {
    return [&journal, non_suspendable](const ModelDefinition& definition) {
        const bool can_sleep = std::find(non_suspendable.begin(), non_suspendable.end(),
                                         definition.id) == non_suspendable.end();
        return std::make_unique<FakeService>(definition.id, can_sleep, journal);
    };
}

ModelState state_of(const ModelRegistry& registry, const std::string& id) {
    return registry.status(id)->state;
}

void lifecycle_under_one_slot() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    ModelRegistry registry({model("a", {"alpha"}), model("b"), model("c")}, policy,
                           factory(journal, {"c"}), true);
    expect(state_of(registry, "a") == ModelState::Unloaded, "nothing loads before it is asked");
    {
        auto lease = registry.acquire("alpha");
        expect(lease.model() == "a", "an alias resolves to its model");
        expect(state_of(registry, "a") == ModelState::Loaded, "acquire loads");
    }
    {
        auto lease = registry.acquire("b");
        expect(state_of(registry, "a") == ModelState::Sleeping, "the idle model sleeps for room");
        expect(state_of(registry, "b") == ModelState::Loaded, "the new model loads");
    }
    {
        auto lease = registry.acquire("a");
        expect(state_of(registry, "a") == ModelState::Loaded, "a sleeping model wakes");
        expect(state_of(registry, "b") == ModelState::Sleeping, "the other one sleeps");
    }
    {
        auto lease = registry.acquire("c");
        expect(state_of(registry, "a") == ModelState::Sleeping, "room again by sleep");
    }
    {
        auto lease = registry.acquire("b");
        expect(state_of(registry, "c") == ModelState::Unloaded,
               "a model that cannot sleep is unloaded for room");
        expect(journal.alive["c"] == 0, "its service is gone");
    }
    const std::vector<std::string> expected{"load a",  "sleep a", "load b",   "sleep b", "wake a",
                                            "sleep a", "load c",  "unload c", "wake b"};
    expect(journal.calls == expected, "the registry asked for exactly these transitions");
    bool unknown = false;
    try {
        (void)registry.acquire("nope");
    } catch (const ModelUnknown&) { unknown = true; }
    expect(unknown, "an unknown model is refused");
    bool not_loaded = false;
    try {
        (void)registry.acquire("c", false);
    } catch (const ModelNotLoaded&) { not_loaded = true; }
    expect(not_loaded, "autoload off refuses a model that is not loaded");
}

void leases_hold_models() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(5);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    auto held = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
    std::atomic<bool> loaded_b{false};
    std::thread other([&] {
        auto lease = registry.acquire("b");
        loaded_b   = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    expect(!loaded_b, "a leased model is not displaced");
    held.reset();
    other.join();
    expect(loaded_b && state_of(registry, "a") == ModelState::Sleeping,
           "the waiting request proceeds once the lease ends");
}

bool wait_for(const std::function<bool()>& done, std::chrono::milliseconds limit) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!done() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return done();
}

void failed_load_answers_its_waiters() {
    std::atomic<int> loads{0};
    std::atomic<bool> broken{true};
    Journal journal;
    const ModelServiceFactory slow = [&](const ModelDefinition& definition) {
        ++loads;
        std::this_thread::sleep_for(std::chrono::milliseconds(300));
        if (broken) { throw std::runtime_error("out of memory"); }
        return std::make_unique<FakeService>(definition.id, true, journal);
    };
    ModelRegistry registry({model("a")}, RegistryPolicy{}, slow, true);
    std::atomic<int> refused{0};
    std::vector<std::thread> requests;
    for (int request = 0; request < 4; ++request) {
        requests.emplace_back([&] {
            try {
                (void)registry.acquire("a");
            } catch (const ModelLoadFailed& error) {
                refused += std::string(error.what()).find("out of memory") != std::string::npos;
            }
        });
    }
    for (std::thread& request : requests) { request.join(); }
    expect(refused == 4 && loads == 1, "one failed load answers every request that waited for it");
    broken = false;
    { auto lease = registry.acquire("a"); }
    expect(loads == 2 && state_of(registry, "a") == ModelState::Loaded,
           "the next request loads the model again");
}

void a_client_that_leaves_stops_waiting() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.switch_after = std::chrono::seconds(1);
    policy.hold_min     = std::chrono::seconds(0);
    policy.client_poll  = std::chrono::milliseconds(50);
    ModelRegistry registry({model("a"), model("b"), model("c")}, policy, factory(journal), true);
    auto running = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
    std::atomic<bool> gone{false}, cancelled{false};
    std::thread waiting([&] {
        try {
            (void)registry.acquire("b", std::nullopt, {}, [&] { return gone.load(); });
        } catch (const ModelWaitCancelled&) { cancelled = true; }
    });
    expect(wait_for([&] { return registry.status("a")->draining; }, std::chrono::seconds(5)),
           "the waiting request drains the busy model");
    gone = true;
    waiting.join();
    expect(cancelled && !registry.status("a")->draining && state_of(registry, "b") == ModelState::Unloaded,
           "a client that left gives the drained model back and loads nothing");
    running.reset();
    { auto lease = registry.acquire("c"); }
    expect(state_of(registry, "c") == ModelState::Loaded, "the room is free for the next request");
}

void sleep_that_fails() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    std::vector<std::string> reports;
    const auto report = [&](const std::string& id, const std::string& error) {
        reports.push_back(id + ": " + error);
    };
    {
        journal.sleepless["a"] = 2;
        ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true, report);
        { auto lease = registry.acquire("a"); }
        { auto lease = registry.acquire("b"); }
        expect(state_of(registry, "a") == ModelState::Sleeping && reports.empty(),
               "a model that still settles a request is asked again");
    }
    {
        journal.sleepless["a"] = -1;
        ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true, report);
        { auto lease = registry.acquire("a"); }
        const auto asked = std::chrono::steady_clock::now();
        { auto lease = registry.acquire("b"); }
        expect(state_of(registry, "a") == ModelState::Unloaded &&
                   std::chrono::steady_clock::now() - asked < std::chrono::seconds(2) &&
                   reports == std::vector<std::string>{"a: no memory for the snapshot"},
               "a model that cannot sleep for good is reported once and unloaded for room");
    }
    {
        reports.clear();
        policy.sleep_idle = std::chrono::seconds(1);
        ModelRegistry registry({model("a")}, policy, factory(journal), true, report);
        { auto lease = registry.acquire("a"); }
        std::this_thread::sleep_for(std::chrono::milliseconds(3500));
        expect(state_of(registry, "a") == ModelState::Loaded && reports.size() == 1,
               "an idle model that cannot sleep stays loaded and is reported once");
    }
}

void idle_unload_leaves_held_models() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max  = 2;
    policy.unload_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("held"), model("asleep")}, policy, factory(journal), true);
    registry.load("held");
    registry.load("asleep");
    registry.sleep("held", true);
    registry.sleep("asleep");
    expect(wait_for([&] { return state_of(registry, "asleep") == ModelState::Unloaded; },
                    std::chrono::seconds(5)),
           "an idle sleeping model is unloaded");
    expect(state_of(registry, "held") == ModelState::Sleeping,
           "a model put to sleep to stay there is not");
}

void busy_model_makes_way() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max   = 1;
    policy.room_timeout = std::chrono::seconds(20);
    policy.switch_after = std::chrono::seconds(1);
    policy.hold_min     = std::chrono::seconds(0);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    auto running = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
    std::atomic<bool> served_b{false}, served_a{false};
    std::thread waiting([&] {
        auto lease = registry.acquire("b");
        served_b   = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    expect(!registry.status("a")->draining, "a busy model keeps taking requests before the delay");
    expect(wait_for([&] { return registry.status("a")->draining; }, std::chrono::seconds(5)),
           "after the delay the busy model drains");
    std::thread late([&] {
        auto lease = registry.acquire("a");
        served_a   = true;
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    expect(!served_a, "a draining model takes no new request");
    expect(!served_b && state_of(registry, "a") == ModelState::Loaded,
           "the running request keeps its model until it ends");
    running.reset();
    waiting.join();
    late.join();
    expect(served_b && served_a, "the waiting model is served, then the drained one again");
    const std::vector<std::string> expected{"load a", "sleep a", "load b", "sleep b", "wake a"};
    expect(journal.calls == expected, "the room a drained model leaves goes to the waiting model");
    expect(!registry.status("a")->draining, "a woken model takes requests again");
}

void hold_and_switch_off() {
    {
        Journal journal;
        RegistryPolicy policy;
        policy.models_max   = 1;
        policy.room_timeout = std::chrono::seconds(20);
        policy.switch_after = std::chrono::seconds(1);
        policy.hold_min     = std::chrono::seconds(3);
        ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
        auto running = std::make_unique<ModelRegistry::Lease>(registry.acquire("a"));
        const auto loaded = std::chrono::steady_clock::now();
        std::thread waiting([&] { auto lease = registry.acquire("b"); });
        expect(wait_for([&] { return registry.status("a")->draining; }, std::chrono::seconds(6)),
               "a held model drains once its hold time has passed");
        expect(std::chrono::steady_clock::now() - loaded >= std::chrono::milliseconds(2900),
               "not before its hold time");
        running.reset();
        waiting.join();
    }
    {
        Journal journal;
        RegistryPolicy policy;
        policy.models_max   = 1;
        policy.room_timeout = std::chrono::seconds(2);
        policy.switch_after = std::chrono::seconds(0);
        ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
        auto running = registry.acquire("a");
        bool refused = false;
        try {
            (void)registry.acquire("b");
        } catch (const ModelLoadFailed&) { refused = true; }
        expect(refused && !registry.status("a")->draining,
               "with switching off a busy model never drains and the request times out");
    }
}

void idle_sleep_and_events() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 2;
    policy.sleep_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("a"), model("b")}, policy, factory(journal), true);
    std::vector<ModelEvent> events;
    std::uint64_t cursor = registry.events(0, std::chrono::milliseconds(0), events);
    { auto lease = registry.acquire("a"); }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Sleeping &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    expect(state_of(registry, "a") == ModelState::Sleeping, "an idle model goes to sleep");
    cursor = registry.events(cursor, std::chrono::milliseconds(0), events);
    std::vector<std::string> states;
    for (const ModelEvent& event : events) { states.push_back(model_state_name(event.state)); }
    const std::vector<std::string> expected{"loading", "loaded", "unloading", "sleeping"};
    expect(states == expected, "the event stream reports every transition in order");
    registry.unload("a");
    expect(state_of(registry, "a") == ModelState::Unloaded && journal.alive["a"] == 0,
           "unload destroys a sleeping model");
    registry.load("b");
    registry.sleep("b");
    expect(state_of(registry, "b") == ModelState::Sleeping, "an explicit sleep");
    registry.load("b");
    expect(state_of(registry, "b") == ModelState::Loaded, "an explicit load wakes it");
}

void observing_is_not_use() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max = 1;
    policy.sleep_idle = std::chrono::seconds(1);
    ModelRegistry registry({model("a")}, policy, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    // A monitor polling the model (GET /props, /metrics) must not keep it awake.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Sleeping &&
           std::chrono::steady_clock::now() < deadline) {
        { auto observed = registry.observe("a"); }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    expect(state_of(registry, "a") == ModelState::Sleeping,
           "an observed but otherwise idle model goes to sleep");
}

void failed_model_reloads() {
    Journal journal;
    RegistryPolicy policy;
    policy.models_max    = 1;
    journal.failing["a"] = false;
    ModelRegistry registry({model("a")}, policy, factory(journal), true);
    { auto lease = registry.acquire("a"); }
    journal.failing["a"] = true;
    const auto deadline  = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (state_of(registry, "a") != ModelState::Unloaded &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    const auto status = registry.status("a");
    expect(status->state == ModelState::Unloaded && status->failed && journal.alive["a"] == 0,
           "a router unloads a model whose Engine failed and reports the failure");
    journal.failing["a"] = false;
    { auto lease = registry.acquire("a"); }
    expect(state_of(registry, "a") == ModelState::Loaded && !registry.status("a")->failed,
           "the next request loads the failed model again");
}

void single_model_mode() {
    Journal journal;
    ModelRegistry registry({model("only")}, RegistryPolicy{}, factory(journal), false);
    registry.load_startup_models();
    expect(state_of(registry, "only") == ModelState::Loaded, "single mode loads its model");
    auto lease = registry.acquire("");
    expect(lease.model() == "only", "a request naming no model gets the one model");
}

GenerationRequest chat(const std::vector<std::string>& turns) {
    GenerationRequest out;
    for (std::size_t index = 0; index < turns.size(); ++index) {
        ChatTurn turn;
        turn.role = index % 2 == 0 ? ninfer::ChatRole::User : ninfer::ChatRole::Assistant;
        turn.content.push_back({.kind = ContentKind::Text, .text = turns[index]});
        // Clients drop it from later requests, so it must not tell two requests apart.
        if (turn.role == ninfer::ChatRole::Assistant && index + 2 >= turns.size()) {
            turn.reasoning_content = "thinking";
        }
        out.messages.push_back(std::move(turn));
    }
    return out;
}

ModelDefinition copy(std::string id, std::string of, std::uint32_t lanes) {
    ModelDefinition out         = model(std::move(id));
    out.copy_of                 = std::move(of);
    out.options.max_concurrency = lanes;
    return out;
}

void copies_of_one_model() {
    Journal journal;
    for (const char* id : {"m", "m@2"}) { journal.failing[id] = false; }
    RegistryPolicy policy;
    policy.models_max = 0;
    ModelRegistry registry({copy("m", "", 2), copy("m@2", "m", 2)}, policy, factory(journal),
                           false);
    registry.load_startup_models();
    expect(state_of(registry, "m") == ModelState::Loaded &&
               state_of(registry, "m@2") == ModelState::Loaded,
           "every copy loads at startup");
    expect(registry.has_copies("m") && registry.has_copies("") && !registry.has_copies("m@2"),
           "requests for the model choose, a copy named by its id does not");

    const std::string document(100000, 'd');
    const auto first_turn  = conversation_marks(chat({document + "one"}));
    const auto second_turn = conversation_marks(chat({document + "one", "answer", "next"}));
    const auto third_turn =
        conversation_marks(chat({document + "one", "answer", "next", "answer 2", "and then"}));
    {
        auto a = registry.acquire("m", std::nullopt, first_turn);
        expect(a.model() == "m" && a.instance() == "m", "the first copy takes the first request");
        auto b = registry.acquire("", std::nullopt, conversation_marks(chat({"hello"})));
        expect(b.model() == "m" && b.instance() == "m@2",
               "a second conversation goes to the idle copy, under the model's name");
    }
    {
        auto other = registry.acquire("m", std::nullopt, conversation_marks(chat({"hi"})));
        expect(other.instance() == "m", "an idle server's first copy takes a new conversation");
        auto next = registry.acquire("m", std::nullopt, second_turn);
        expect(next.instance() == "m", "the next turn returns to the copy that read it");
        auto after = registry.acquire("m", std::nullopt, third_turn);
        expect(after.instance() == "m@2",
               "waiting for a lane costs more than reading 100 KB again");
    }
    {
        auto again = registry.acquire("m", std::nullopt, third_turn);
        expect(again.instance() == "m@2", "the copy that read the most of it serves");
    }
    journal.failing["m@2"] = true;
    {
        auto next = registry.acquire("m", std::nullopt, third_turn);
        expect(next.instance() == "m", "a copy whose Engine failed takes no request");
        auto named = registry.acquire("m@2");
        expect(named.instance() == "m@2", "a copy answers to its own id");
    }
    bool refused = false;
    try {
        ModelRegistry wrong({model("a"), model("b")}, policy, factory(journal), false);
    } catch (const std::invalid_argument&) { refused = true; }
    expect(refused, "a single-model server takes copies of its model only");
}

void conversation_prefixes() {
    const auto shorter = conversation_marks(chat({"a", "b", "c"}));
    const auto longer  = conversation_marks(chat({"a", "b", "c", "d", "e"}));
    expect(shorter.size() == 3 && longer.size() == 5 &&
               std::equal(shorter.begin(), shorter.end(), longer.begin()),
           "a longer conversation starts with the marks of the shorter one");
    expect(conversation_marks(chat({"ab"})) != conversation_marks(chat({"a", "b"})),
           "a message's end is part of its mark");
    GenerationRequest raw;
    raw.raw_prompt   = std::vector<RawPromptPiece>{{.text = std::string(10000, 'x')}};
    const auto marks = conversation_marks(raw);
    expect(marks.size() == 3 && marks[0].bytes == 4096 && marks.back().bytes == 10000,
           "a raw prompt has a mark every 4 KiB and at its end");
    ConversationHomes homes(2);
    homes.record(shorter);
    expect(homes.known_bytes(longer) == 3 && homes.known_bytes({shorter[0]}) == 0,
           "the marks are bounded and the oldest goes first");
}

void catalog() {
    const auto preset = ninfer::product::parse_config_text(R"(
version = 1
; shared by every model
[*]
max-context = 8192
model-suspend = true

[small]
model = /models/small.ninfer
alias = s, tiny
kv-capacity = 4096
load-on-startup = true

[big]
artifact = "/models/big.ninfer"
model-suspend = false
device-profile = off
)");
    const std::vector<ninfer::product::ArgumentLayer> router{
        {.source = "command line", .arguments = {"--kv-capacity", "16384"}}};
    const auto models = build_catalog(std::nullopt, preset, router);
    expect(models.size() == 2, "two models from the preset");
    const CatalogModel& small = models[0].id == "small" ? models[0] : models[1];
    const CatalogModel& big   = models[0].id == "small" ? models[1] : models[0];
    expect(small.artifact == "/models/small.ninfer" && small.load_on_startup,
           "path and startup flag");
    expect(small.aliases == std::vector<std::string>({"s", "tiny"}), "aliases");
    // Layers, lowest precedence first: the global section, the model's section, the router's own.
    expect(small.layers.size() == 3 && small.layers[0].source == "preset [*]" &&
               small.layers[1].source == "preset [small]" &&
               small.layers[2].source == "command line",
           "global, then model, then command line, so the command line wins");
    expect(small.layers[0].arguments ==
               std::vector<std::string>({"--max-context", "8192", "--model-suspend"}),
           "the global section's options; `version` is not an option");
    expect(small.layers[1].arguments == std::vector<std::string>({"--kv-capacity", "4096"}),
           "the model's own options, without its catalog keys");
    expect(big.artifact == "/models/big.ninfer", "quoted path");
    // `false` turns a switch off; any other word, `off` included, is the option's value.
    expect(big.layers[1].arguments ==
               std::vector<std::string>({"--no-model-suspend", "--device-profile", "off"}),
           "false is --no-KEY and off is a value");
    bool duplicate = false;
    try {
        (void)build_catalog(std::nullopt,
                            ninfer::product::parse_config_text(
                                "[a]\nmodel=/x.ninfer\nalias=b\n[b]\nmodel=/y.ninfer\n"),
                            {});
    } catch (const std::invalid_argument&) { duplicate = true; }
    expect(duplicate, "an alias may not repeat another model's id");

    const auto directory = std::filesystem::temp_directory_path() / "ninfer_catalog_test";
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory / "nested");
    std::ofstream(directory / "flat.ninfer") << "x";
    std::ofstream(directory / "nested" / "weights.ninfer") << "x";
    std::ofstream(directory / "readme.txt") << "x";
    const auto found = discover_models(directory);
    expect(found.size() == 2 && found[0].id == "flat" && found[1].id == "nested",
           "a models directory yields its artifacts and single-artifact subdirectories");

    // Tables lie beside the models that name them: "nested" wants d2, "flat" a table that is not
    // there, "two" holds two models.
    for (const char* name : {"nested/table-d1.ninfer", "nested/table-d2.ninfer", "table-d3.ninfer",
                             "two/x.ninfer", "two/y.ninfer", "two/table-d4.ninfer"}) {
        std::filesystem::create_directories((directory / name).parent_path());
        std::ofstream(directory / name) << "x";
    }
    const ArtifactTableReader table_of = [](const std::filesystem::path& path) -> ArtifactTable {
        const std::string stem = path.stem().string();
        if (stem.starts_with("table-")) { return {.alone = true, .digest = stem.substr(6)}; }
        if (stem == "weights") { return {.alone = false, .digest = "d2"}; }
        if (stem == "flat") { return {.alone = false, .digest = "d9"}; }
        return {};
    };
    const auto told = discover_models(directory, table_of);
    expect(told.size() == 2 && told[0].id == "flat" &&
               told[0].table.filename() == "table-d3.ninfer" && told[1].id == "nested" &&
               told[1].table.filename() == "table-d2.ninfer",
           "tables are no models, and a model takes the one it names or the only one beside it");
    const auto served = build_catalog(
        directory, ninfer::product::parse_config_text("[*]\nmodel-suspend=true\n[nested]\n"
                                                      "model-suspend=true\n"),
        router, table_of);
    expect(served.size() == 2 && served[1].layers.size() == 4 &&
               served[1].layers[0].arguments ==
                   std::vector<std::string>({"--ngram-table", told[1].table.string()}) &&
               !served[0].needs_suspend && served[1].needs_suspend,
           "the table is the lowest layer, and only a model's own section needs suspend");
    expect(discover_models(directory).size() == 4,
           "without the headers every artifact counts and a subdirectory is one model");
    std::filesystem::remove_all(directory);
}

} // namespace

int main() {
    try {
        lifecycle_under_one_slot();
        leases_hold_models();
        busy_model_makes_way();
        hold_and_switch_off();
        idle_sleep_and_events();
        observing_is_not_use();
        failed_model_reloads();
        failed_load_answers_its_waiters();
        a_client_that_leaves_stops_waiting();
        sleep_that_fails();
        idle_unload_leaves_held_models();
        single_model_mode();
        copies_of_one_model();
        conversation_prefixes();
        catalog();
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " expectation(s) failed\n";
        return 1;
    }
    std::cout << "model registry: ok\n";
    return 0;
}

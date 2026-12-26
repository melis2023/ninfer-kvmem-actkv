#include "lexer.h"
#include "runtime.h"
#include "value.h"
#include "utils.h"
#include "unicode.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <vector>

#ifdef _MSC_VER
#    include <intrin.h>
#endif

namespace jinja {

namespace {

const char* stack_position() {
#ifdef _MSC_VER
    return static_cast<const char*>(_AddressOfReturnAddress());
#else
    return static_cast<const char*>(__builtin_frame_address(0));
#endif
}

// A render needs a thread of 1 MiB, Windows' default. Linux gives 8 MiB, macOS only 512 KiB.
constexpr std::ptrdiff_t kStackBytes = 512 * 1024;

// Appends what `stmts` print to `out`, up to {% break %} or {% continue %}.
void exec_statements(const statements& stmts, context& ctx, jinja::string& out) {
    for (const auto& stmt : stmts) {
        const value result = stmt->execute(ctx);
        // A statement gives the string it prints, or undefined when it prints nothing.
        if (is_val<value_string>(result)) out.append(result->val_str);
        if (ctx.control != loop_control::none) return;
    }
}

value_string exec_statements(const statements& stmts, context& ctx) {
    auto result = mk_val<value_string>();
    exec_statements(stmts, ctx, result->val_str);
    return result;
}

void add_assigned_names(const statement_ptr& target, std::vector<std::string>& names) {
    if (const auto* name = cast_stmt<identifier>(target)) {
        if (std::find(names.begin(), names.end(), name->val) == names.end()) {
            names.push_back(name->val);
        }
    } else if (const auto* tuple = cast_stmt<tuple_literal>(target)) {
        for (const auto& item : tuple->val) add_assigned_names(item, names);
    }
}

// The variables that {% set %} and {% macro %} bind in the scope of `stmts`, also under {% if %}.
// Loops, macros and blocks inside have scopes of their own.
void add_assigned_names(const statements& stmts, std::vector<std::string>& names) {
    for (const auto& stmt : stmts) {
        if (const auto* set = cast_stmt<set_statement>(stmt)) {
            add_assigned_names(set->assignee, names);
        } else if (const auto* macro = cast_stmt<macro_statement>(stmt)) {
            add_assigned_names(macro->name, names);
        } else if (const auto* branch = cast_stmt<if_statement>(stmt)) {
            add_assigned_names(branch->body, names);
            add_assigned_names(branch->alternate, names);
        }
    }
}

// The variables `names` as they were, for a scope that shares its parent's context.
class saved_variables {
public:
    saved_variables(context& ctx, const std::vector<std::string>& names) : ctx(ctx), names(names) {
        before.reserve(names.size());
        for (const auto& name : names) before.push_back(ctx.get_val(name));
    }

    void restore() const {
        for (size_t i = 0; i < names.size(); ++i) ctx.set_val(names[i], before[i]);
    }

private:
    context& ctx;
    const std::vector<std::string>& names;
    std::vector<value> before;
};

// The arguments of a call: *list among the positional ones, which come first, **dict among the
// keyword ones.
void gather_args(const statements& exprs, context& ctx, func_args& args) {
    std::vector<value> keywords;
    for (const auto& expr : exprs) {
        const auto* spread = cast_stmt<spread_expression>(expr);
        if (!spread) {
            value val = expr->execute(ctx);
            if (is_val<value_kwarg>(val)) {
                keywords.push_back(std::move(val));
            } else {
                args.push_back(val);
            }
            continue;
        }
        const value unpacked = spread->argument->execute(ctx);
        if (!spread->keywords) {
            for (const auto& item : sequence_items(unpacked)) args.push_back(item);
        } else if (is_val<value_object>(unpacked)) {
            for (const auto& [key, val] : unpacked->as_ordered_object()) {
                if (!is_val<value_string>(key)) {
                    throw std::runtime_error("** keys must be strings, got " + key->type());
                }
                keywords.push_back(mk_val<value_kwarg>(key, val));
            }
        } else {
            throw std::runtime_error("Argument after ** must be a mapping, not " +
                                     unpacked->type());
        }
    }
    for (const auto& keyword : keywords) args.push_back(keyword);
}

// Binds a loop's or a {% set %}'s target, a name or a tuple of targets, to `val`.
void assign(const statement_ptr& target, const value& val, context& ctx) {
    if (const auto* name = cast_stmt<identifier>(target)) {
        ctx.set_val(name->val, val);
        return;
    }
    const auto* tuple = cast_stmt<tuple_literal>(target);
    if (!tuple) throw std::runtime_error("Cannot unpack to non-identifier: " + target->type());
    if (!is_val<value_array>(val) && !is_val<value_string>(val) && !is_val<value_object>(val)) {
        throw std::runtime_error("Cannot unpack non-iterable type: " + val->type());
    }
    const auto items = sequence_items(val);
    if (items.size() != tuple->val.size()) {
        throw std::runtime_error(std::string("Too ") +
                                 (tuple->val.size() > items.size() ? "few" : "many") +
                                 " items to unpack");
    }
    for (size_t i = 0; i < items.size(); ++i) assign(tuple->val[i], items[i], ctx);
}

} // namespace

static std::string get_line_col(const std::string& source, size_t pos) {
    size_t line = 1;
    size_t col  = 1;
    for (size_t i = 0; i < pos && i < source.size(); i++) {
        if (source[i] == '\n') {
            line++;
            col = 1;
        } else {
            col++;
        }
    }
    return "line " + std::to_string(line) + ", column " + std::to_string(col);
}

namespace {

// Notes the statement that an exception first leaves. Destructors do that without a catch in every
// statement, whose rethrows would each hold their stack until the last one on Windows.
class failure_note {
public:
    failure_note(const context& ctx, const statement& node) : ctx(ctx), node(node) {}

    failure_note(const failure_note&)            = delete;
    failure_note& operator=(const failure_note&) = delete;

    ~failure_note() {
        if (ctx.failed && !*ctx.failed && std::uncaught_exceptions() > exceptions) {
            *ctx.failed = &node;
        }
    }

private:
    const context& ctx;
    const statement& node;
    int exceptions = std::uncaught_exceptions();
};

} // namespace

value statement::execute(context& ctx) {
    if (ctx.checkpoint) ctx.checkpoint();
    const failure_note note(ctx, *this);
    if (ctx.stack_base && std::abs(ctx.stack_base - stack_position()) > kStackBytes) {
        throw raised_exception("macro calls or expressions nested too deeply");
    }
    return execute_impl(ctx);
}

value identifier::execute_impl(context& ctx) {
    auto it              = ctx.get_val(val);
    const auto& builtins = global_builtins();
    if (!it->is_undefined()) {

        return it;
    } else if (builtins.find(val) != builtins.end()) {
        return mk_val<value_func>(val, builtins.at(val));
    } else {
        return mk_val<value_undefined>(val);
    }
}

value object_literal::execute_impl(context& ctx) {
    auto obj = mk_val<value_object>();
    for (const auto& pair : val) {
        value key = pair.first->execute(ctx);
        value val = pair.second->execute(ctx);
        obj->insert(key, val);
    }
    return obj;
}

static operation parse_operation(const token& op) {
    static const std::map<std::string, operation> operations = {
        {"and", operation::logical_and}, {"or", operation::logical_or},
        {"==", operation::equal},        {"!=", operation::not_equal},
        {"<", operation::less},          {"<=", operation::less_equal},
        {">", operation::greater},       {">=", operation::greater_equal},
        {"in", operation::in},           {"not in", operation::not_in},
        {"+", operation::add},           {"-", operation::subtract},
        {"*", operation::multiply},      {"/", operation::divide},
        {"//", operation::floor_divide}, {"%", operation::modulo},
        {"**", operation::power},        {"~", operation::concatenate},
    };
    const auto it = operations.find(op.value);
    if (it == operations.end()) throw std::runtime_error("Unknown operator " + op.value);
    return it->second;
}

binary_expression::binary_expression(const token& op, statement_ptr&& left, statement_ptr&& right)
    : op(parse_operation(op)), left(std::move(left)), right(std::move(right)) {
    chk_type<expression>(this->left);
    chk_type<expression>(this->right);
}

value binary_expression::execute_impl(context& ctx) {
    value left_val = left->execute(ctx);
    if (op == operation::logical_and) {
        return left_val->as_bool() ? right->execute(ctx) : std::move(left_val);
    }
    if (op == operation::logical_or) {
        return left_val->as_bool() ? std::move(left_val) : right->execute(ctx);
    }
    return arithmetic(op, left_val, right->execute(ctx));
}

comparison_expression::comparison_expression(statement_ptr&& first,
                                             std::vector<std::pair<token, statement_ptr>>&& rest)
    : first(std::move(first)) {
    chk_type<expression>(this->first);
    for (auto& [op, operand] : rest) {
        chk_type<expression>(operand);
        this->rest.emplace_back(parse_operation(op), std::move(operand));
    }
}

value comparison_expression::execute_impl(context& ctx) {
    value left = first->execute(ctx);
    for (const auto& [op, operand] : rest) {
        value right = operand->execute(ctx);
        bool holds  = false;
        switch (op) {
        case operation::equal:
            holds = value_compare(left, right, value_compare_op::eq);
            break;
        case operation::not_equal:
            holds = value_compare(left, right, value_compare_op::ne);
            break;
        case operation::less:
            holds = value_compare(left, right, value_compare_op::lt);
            break;
        case operation::less_equal:
            holds = value_compare(left, right, value_compare_op::le);
            break;
        case operation::greater:
            holds = value_compare(left, right, value_compare_op::gt);
            break;
        case operation::greater_equal:
            holds = value_compare(left, right, value_compare_op::ge);
            break;
        case operation::in:
            holds = value_contains(right, left);
            break;
        case operation::not_in:
            holds = !value_contains(right, left);
            break;
        default:
            throw std::runtime_error("Not a comparison");
        }
        if (!holds) return mk_val<value_bool>(false);
        left = std::move(right);
    }
    return mk_val<value_bool>(true);
}

// The method `name` of `object`, or nothing.
static value find_method(const value& object, const std::string& name) {
    const auto& methods = object->get_methods();
    const auto it       = methods.find(name);
    return it == methods.end() ? nullptr : mk_val<value_func>(name, it->second, object);
}

value get_item(const value& object, const value& key) {
    value missing = mk_val<value_undefined>(is_val<value_string>(key) ? key->as_string().str()
                                                                      : "object_property");
    if (is_val<value_object>(object)) {
        if (key->is_immutable() && key->is_hashable()) {
            const value found = object->at(key, missing);
            if (found != missing) return found;
        }
    } else if ((is_val<value_array>(object) || is_val<value_string>(object)) &&
               (is_val<value_int>(key) || is_val<value_bool>(key))) {
        int64_t index = key->as_int();
        if (is_val<value_array>(object)) return object->at(index, missing);
        const auto str  = object->as_string();
        const auto size = static_cast<int64_t>(str.length());
        if (index < 0) index += size;
        if (index < 0 || index >= size) return missing;
        return mk_val<value_string>(str.slice(index, index + 1));
    }
    if (is_val<value_string>(key)) {
        if (value method = find_method(object, key->as_string().str())) return method;
    }
    return missing;
}

static const std::string& filter_alias(const std::string& name) {
    static const std::map<std::string, std::string> aliases = {
        {"count", "length"}, {"d", "default"}, {"e", "escape"}, {"trim", "strip"}};
    const auto it = aliases.find(name);
    return it == aliases.end() ? name : it->second;
}

bool is_filter(const std::string& name) {
    static const std::set<std::string> filters = {
        "abs",    "capitalize", "count",      "d",       "default", "dictsort", "e",
        "escape", "first",      "float",      "format",  "indent",  "int",      "items",
        "join",   "last",       "length",     "list",    "lower",   "map",      "max",
        "min",    "reject",     "rejectattr", "replace", "reverse", "round",    "safe",
        "select", "selectattr", "sort",       "string",  "sum",     "title",    "tojson",
        "trim",   "unique",     "upper"};
    return filters.contains(name);
}

value apply_filter(std::string name, value input, const func_args& args) {
    name = filter_alias(name);
    // These filters read any value as its text.
    if (!input->is_undefined() && !is_val<value_string>(input) &&
        (name == "capitalize" || name == "escape" || name == "format" || name == "indent" ||
         name == "lower" || name == "replace" || name == "strip" || name == "title" ||
         name == "upper")) {
        input = mk_val<value_string>(input->as_string());
    }
    const auto& filters = input->get_builtins();
    const auto it       = filters.find(name);
    if (it == filters.end()) {
        throw std::runtime_error("Unknown (built-in) filter '" + name + "' for type " +
                                 input->type());
    }
    return value_func_t(name, it->second, input).invoke(args);
}

static value apply_filter(value input, const statement_ptr& filter, context& ctx) {
    func_args args(ctx);
    const auto* name = cast_stmt<identifier>(filter);
    if (const auto* call = cast_stmt<call_expression>(filter)) {
        name = cast_stmt<identifier>(call->callee);
        gather_args(call->args, ctx, args);
    }
    if (!name) throw std::runtime_error("Invalid filter expression");
    return apply_filter(name->val, std::move(input), args);
}

value filter_expression::execute_impl(context& ctx) {
    return apply_filter(operand->execute(ctx), filter, ctx);
}

filter_statement::filter_statement(statement_ptr&& filter, statements&& body)
    : filter(std::move(filter)), body(std::move(body)) {
    chk_type<identifier, call_expression>(this->filter);
    add_assigned_names(this->body, body_assigns);
}

value filter_statement::execute_impl(context& ctx) {
    const saved_variables outer(ctx, body_assigns);
    value printed = exec_statements(body, ctx);
    outer.restore();
    // {% break %} and {% continue %} leave the block without its text.
    if (ctx.control != loop_control::none) return mk_val<value_undefined>();
    // The filter's text is printed, whatever the filter gives.
    return mk_val<value_string>(apply_filter(std::move(printed), filter, ctx)->as_string());
}

bool apply_test(const std::string& name, const value& input, const func_args& args) {
    // NOTE: "value is something" translates to function call "test_is_something(value)"
    const auto& builtins = global_builtins();
    const auto it        = builtins.find("test_is_" + name);
    if (it == builtins.end()) throw std::runtime_error("Unknown test '" + name + "'");
    return value_func_t(name, it->second, input).invoke(args)->as_bool();
}

value test_expression::execute_impl(context& ctx) {
    const value input = operand->execute(ctx);
    func_args args(ctx);
    const auto* name = cast_stmt<identifier>(test);
    if (const auto* call = cast_stmt<call_expression>(test)) {
        name = cast_stmt<identifier>(call->callee);
        gather_args(call->args, ctx, args);
    }
    if (!name) throw std::runtime_error("Invalid test expression");
    return mk_val<value_bool>(apply_test(name->val, input, args) != negate);
}

value unary_expression::execute_impl(context& ctx) {
    value operand_val = argument->execute(ctx);
    if (op.value == "not") return mk_val<value_bool>(!operand_val->as_bool());
    if (!operand_val->is_numeric()) {
        throw std::runtime_error("Unary " + op.value + " operator requires numeric operand");
    }
    // 0 - x would lose the sign of a zero
    if (is_val<value_float>(operand_val)) {
        return op.value == "-" ? mk_val<value_float>(-operand_val->as_float())
                               : value(std::move(operand_val));
    }
    return arithmetic(op.value == "-" ? operation::subtract : operation::add, mk_val<value_int>(0),
                      operand_val);
}

value if_statement::execute_impl(context& ctx) {
    return exec_statements(test->execute(ctx)->as_bool() ? body : alternate, ctx);
}

namespace {

// What a loop's body asks of its `loop`.
struct loop_uses {
    bool any   = false;
    bool ahead = false; // more than the iterations up to its own
};

loop_uses find_loop_uses(const statements& stmts) {
    loop_uses found;
    context walk;
    walk.visitor = [&](bool, statement* node, const std::vector<visitor_pair>& children) {
        if (found.ahead) return;
        if (const auto* member = dynamic_cast<const member_expression*>(node);
            member && !member->computed) {
            const auto* object   = cast_stmt<identifier>(member->object);
            const auto* property = cast_stmt<identifier>(member->property);
            if (object && property && object->val == "loop" &&
                (property->val == "index" || property->val == "index0" ||
                 property->val == "depth" || property->val == "depth0" ||
                 property->val == "first" || property->val == "previtem")) {
                found.any = true;
                return;
            }
        }
        if (const auto* id = dynamic_cast<const identifier*>(node); id && id->val == "loop") {
            found = {.any = true, .ahead = true};
            return;
        }
        for (const auto& [_, nodes] : children) {
            for (statement* child : nodes) {
                if (child) child->visit(walk);
            }
        }
    };
    for (const auto& stmt : stmts) {
        if (stmt) stmt->visit(walk);
    }
    return found;
}

} // namespace

for_statement::for_statement(statement_ptr&& loopvar, statement_ptr&& iterable,
                             statement_ptr&& test, statements&& body, statements&& default_block)
    : loopvar(std::move(loopvar)), iterable(std::move(iterable)), test(std::move(test)),
      body(std::move(body)), default_block(std::move(default_block)) {
    chk_type<identifier, tuple_literal>(this->loopvar);
    chk_type<expression>(this->iterable);
    chk_type<expression>(this->test);
    const loop_uses uses = find_loop_uses(this->body);
    body_uses_loop       = uses.any;
    body_looks_ahead     = uses.ahead;
    add_assigned_names(this->body, body_assigns);
    add_assigned_names(this->default_block, default_assigns);
}

value for_statement::execute_impl(context& ctx) {
    context scope(ctx); // new scope for loop variables

    const value sequence = iterable->execute(scope);
    if (!is_val<value_array>(sequence) && !is_val<value_object>(sequence) &&
        !is_val<value_string>(sequence) && !sequence->is_undefined()) {
        throw std::runtime_error("Expected iterable or object type in for loop: got " +
                                 sequence->type());
    }

    std::vector<value> items;
    if (is_val<value_object>(sequence) && is_stmt<tuple_literal>(loopvar)) {
        // case example: {% for key, value in dict %}
        for (const auto& entry : sequence->as_ordered_object()) {
            items.push_back(mk_val<value_tuple>(entry));
        }
    } else {
        items = sequence_items(sequence);
    }

    const auto selected = [&](const value& item) {
        assign(loopvar, item, scope);
        return test->execute(scope)->as_bool();
    };
    // {% for x in items if test %}: the test sees what the iterations before it did, unless the
    // body asks for those behind it.
    const bool lazy = test && !body_looks_ahead;
    if (test && !lazy) {
        std::erase_if(items, [&](const value& item) { return !selected(item); });
    }

    auto result = mk_val<value_string>();
    const saved_variables outer(scope, body_assigns);
    bool noIteration = true;
    int64_t taken    = 0; // iterations so far
    value previous   = mk_val<value_undefined>("previtem");
    for (size_t i = 0; i < items.size(); i++) {
        if (ctx.checkpoint) ctx.checkpoint();
        if (taken > 0) outer.restore(); // each iteration has variables of its own
        if (lazy && !selected(items[i])) continue;
        if (body_uses_loop) {
            value_object loop_obj  = mk_val<value_object>();
            loop_obj->has_builtins = false; // loop object has no builtins
            loop_obj->insert("index", mk_val<value_int>(taken + 1));
            loop_obj->insert("index0", mk_val<value_int>(taken));
            loop_obj->insert("depth", mk_val<value_int>(1)); // no loop here is recursive
            loop_obj->insert("depth0", mk_val<value_int>(0));
            loop_obj->insert("first", mk_val<value_bool>(taken == 0));
            loop_obj->insert("previtem", previous);
            if (!lazy) {
                loop_obj->insert("revindex", mk_val<value_int>(items.size() - i));
                loop_obj->insert("revindex0", mk_val<value_int>(items.size() - i - 1));
                loop_obj->insert("last", mk_val<value_bool>(i == items.size() - 1));
                loop_obj->insert("length", mk_val<value_int>(items.size()));
                loop_obj->insert("nextitem", i + 1 < items.size()
                                                 ? items[i + 1]
                                                 : mk_val<value_undefined>("nextitem"));
            }
            scope.set_val("loop", loop_obj);
        }
        ++taken;
        previous = items[i];
        assign(loopvar, items[i], scope);
        exec_statements(body, scope, result->val_str);
        const auto control = std::exchange(scope.control, loop_control::none);
        if (control == loop_control::stop) break;
        if (control == loop_control::skip) continue;
        noIteration = false;
    }

    if (noIteration) {
        const saved_variables around(ctx, default_assigns);
        exec_statements(default_block, ctx, result->val_str);
        around.restore();
    }
    return result;
}

set_statement::set_statement(statement_ptr&& assignee, statement_ptr&& value, statements&& filters,
                             statements&& body)
    : assignee(std::move(assignee)), val(std::move(value)), filters(std::move(filters)),
      body(std::move(body)) {
    chk_type<expression>(this->assignee);
    chk_type<expression>(this->val);
    add_assigned_names(this->body, body_assigns);
}

value set_statement::execute_impl(context& ctx) {
    value rhs;
    if (val) {
        rhs = val->execute(ctx);
    } else {
        const saved_variables outer(ctx, body_assigns);
        rhs = exec_statements(body, ctx);
        outer.restore();
        if (ctx.control != loop_control::none) return mk_val<value_undefined>();
        for (const auto& filter : filters) rhs = apply_filter(std::move(rhs), filter, ctx);
    }

    if (const auto* member = cast_stmt<member_expression>(assignee)) {
        // case: {% set ns.my_var = value %}
        if (member->computed) { throw std::runtime_error("Cannot assign to computed member"); }
        if (!is_stmt<identifier>(member->property)) {
            throw std::runtime_error("Cannot assign to member with non-identifier property");
        }
        value object = member->object->execute(ctx);
        if (!is_val<value_object>(object)) {
            throw std::runtime_error("Cannot assign to member of non-object");
        }
        cast_val<value_object>(object)->insert(cast_stmt<identifier>(member->property)->val, rhs);
    } else {
        // case: {% set my_var = value %} or {% set a, b = value %}
        assign(assignee, rhs, ctx);
    }
    return mk_val<value_undefined>();
}

static void bind_parameters(const std::string& name, const statements& parameters,
                            const func_args& args, context& ctx) {
    std::vector<value> positional;
    std::map<std::string, value> named;
    for (const auto& input : args.get_args()) {
        if (is_val<value_kwarg>(input)) {
            const auto* keyword = cast_val<value_kwarg>(input);
            if (!named.emplace(keyword->key, keyword->val).second)
                throw std::runtime_error("duplicate macro argument: " + keyword->key);
        } else
            positional.push_back(input);
    }
    if (positional.size() > parameters.size())
        throw std::runtime_error("too many arguments to macro " + name);
    for (size_t i = 0; i < parameters.size(); ++i) {
        const auto* plain        = cast_stmt<identifier>(parameters[i]);
        const auto* with_default = cast_stmt<keyword_argument_expression>(parameters[i]);
        if (!plain && (!with_default || !is_stmt<identifier>(with_default->key))) {
            throw std::runtime_error("invalid parameter in macro " + name);
        }
        const auto key = plain ? plain->val : cast_stmt<identifier>(with_default->key)->val;
        value input;
        if (const auto it = named.find(key); it != named.end()) {
            if (i < positional.size()) throw std::runtime_error("duplicate macro argument: " + key);
            input = it->second;
            named.erase(it);
        } else if (i < positional.size())
            input = positional[i];
        else if (with_default)
            input = with_default->val->execute(ctx);
        else
            input = mk_val<value_undefined>(key);
        ctx.set_val(key, input);
    }
    // What {% call %} passes to the macro it calls.
    if (const auto it = named.find("caller"); it != named.end()) {
        ctx.set_val(it->first, it->second);
        named.erase(it);
    }
    if (!named.empty()) throw std::runtime_error("unknown macro argument: " + named.begin()->first);
}

value macro_statement::execute_impl(context& ctx) {
    if (!is_stmt<identifier>(this->name)) {
        throw std::runtime_error("Macro name must be an identifier");
    }
    std::string name = cast_stmt<identifier>(this->name)->val;

    const func_handler func = [this, name,
                               scope = ctx.capture_scope()](const func_args& args) -> value {
        context macro_ctx(args.ctx, scope);
        macro_ctx.set_val("caller", mk_val<value_undefined>("caller"));
        bind_parameters(name, this->args, args, macro_ctx);

        // execute macro body
        auto res = exec_statements(this->body, macro_ctx);
        return res;
    };

    ctx.set_val(name, mk_val<value_func>(name, func));
    return mk_val<value_undefined>();
}

value call_statement::execute_impl(context& ctx) {
    auto call_expr = cast_stmt<call_expression>(this->call);
    if (!call_expr) { throw std::runtime_error("Call statement requires a valid call expression"); }

    value callee_val = call_expr->callee->execute(ctx);
    if (!is_val<value_func>(callee_val)) {
        throw std::runtime_error("Callee is not a function: got " + callee_val->type());
    }
    auto* callee_func = cast_val<value_func>(callee_val);

    const func_handler func = [this, scope = ctx.capture_scope()](const func_args& args) -> value {
        context block_ctx(args.ctx, scope);

        bind_parameters("caller", this->caller_args, args, block_ctx);

        auto res = exec_statements(this->body, block_ctx);
        return res;
    };

    func_args args(ctx);
    gather_args(call_expr->args, ctx, args);
    args.push_back(mk_val<value_kwarg>("caller", mk_val<value_func>("caller", func)));
    return callee_func->invoke(args);
}

value member_expression::execute_impl(context& ctx) {
    value object = this->object->execute(ctx);

    if (this->computed) {
        // syntax: obj[expr]
        if (const auto* s = cast_stmt<slice_expression>(this->property)) {
            const auto bound = [&](const statement_ptr& expr) -> value {
                return expr ? expr->execute(ctx) : mk_val<value_undefined>();
            };
            const value start = bound(s->start_expr);
            const value stop  = bound(s->stop_expr);
            return slice_value(object, start, stop, bound(s->step_expr), ctx);
        }
        return get_item(object, this->property->execute(ctx));
    }
    if (const auto* index = cast_stmt<integer_literal>(this->property)) {
        // syntax: obj.index
        return get_item(object, mk_val<value_int>(index->val));
    }

    // syntax: obj.prop
    const auto* name = cast_stmt<identifier>(this->property);
    if (!name) throw std::runtime_error("Static member property must be an identifier");
    // behavior of jinja2: when obj has both a method and a key of this name, obj.prop is the
    // method, while obj['prop'] is the key's value.
    // example: {"obj": {"items": 123}} -> obj.items is the method, obj['items'] is 123
    if (value method = find_method(object, name->val)) return method;
    return get_item(object, mk_val<value_string>(name->val));
}

value call_expression::execute_impl(context& ctx) {
    // gather arguments
    func_args args(ctx);
    gather_args(this->args, ctx, args);
    // execute callee
    value callee_val = callee->execute(ctx);
    if (!is_val<value_func>(callee_val)) {
        // A method of none or of a missing value gives what the filter does: `missing.items()` is
        // empty. `missing.items` alone is undefined.
        const auto* member = cast_stmt<member_expression>(callee);
        const auto* name =
            member && !member->computed ? cast_stmt<identifier>(member->property) : nullptr;
        if (name) {
            const value object = member->object->execute(ctx);
            if (object->is_none() || object->is_undefined()) {
                const auto& filters = object->get_builtins();
                if (const auto it = filters.find(name->val); it != filters.end()) {
                    return mk_val<value_func>(name->val, it->second, object)->invoke(args);
                }
            }
        }
        throw std::runtime_error("Callee is not a function: got " + callee_val->type());
    }
    auto* callee_func = cast_val<value_func>(callee_val);
    return callee_func->invoke(args);
}

value keyword_argument_expression::execute_impl(context& ctx) {
    if (!is_stmt<identifier>(key)) {
        throw std::runtime_error("Keyword argument key must be identifiers");
    }

    std::string k = cast_stmt<identifier>(key)->val;

    value v = val->execute(ctx);

    return mk_val<value_kwarg>(k, v);
}

value_string runtime::execute(const program& prog) {
    const statement* failed = nullptr;
    ctx.failed              = &failed;
    ctx.stack_base          = stack_position();
    try {
        return exec_statements(prog.body, ctx);
    } catch (const std::exception& e) {
        if (!failed) throw;
        const std::string& source = *ctx.src;
        std::ostringstream oss;
        if (source.empty()) {
            oss << "\nError executing " << failed->type() << " at position " << failed->pos << ": "
                << e.what();
        } else {
            oss << "\n------------\n";
            oss << "While executing " << failed->type() << " at "
                << get_line_col(source, failed->pos) << " in source:\n";
            oss << peak_source(source, failed->pos) << "\n";
            oss << "Error: " << e.what();
        }
        throw raised_exception(oss.str());
    }
}

std::string runtime::debug_dump_program(const program& prog, const std::string& src) {
    std::ostringstream oss;
    size_t lvl = 0;
    context ctx;
    ctx.src.reset(new std::string(src));

    auto indent = [](size_t lvl) -> std::string { return std::string(lvl * 2, ' '); };

    ctx.visitor = [&](bool is_leaf, statement* node, std::vector<visitor_pair> children) {
        oss << indent(lvl) << node->type() << ":\n";
        lvl++;
        if (is_leaf) {
            const auto& pos = node->pos;
            oss << indent(lvl) << "(leaf) at " << get_line_col(src, pos) << " in source:\n";
            std::string snippet = peak_source(src, pos);
            string_replace_all(snippet, "\n", "\n" + indent(lvl));
            oss << indent(lvl) << snippet << "\n";
        } else {
            for (auto& [label, children_vec] : children) {
                oss << indent(lvl) << label << ":\n";
                lvl++;
                if (children_vec.empty()) {
                    oss << indent(lvl) << "<empty>\n\n";
                } else {
                    for (auto* child : children_vec) {
                        if (!child) { continue; }
                        child->visit(ctx);
                    }
                }
                lvl--;
            }
        }
        lvl--;
    };

    for (const auto& stmt : prog.body) { stmt->visit(ctx); }

    return oss.str();
}

} // namespace jinja

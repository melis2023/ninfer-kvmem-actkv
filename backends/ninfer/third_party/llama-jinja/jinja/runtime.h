#pragma once

#include "lexer.h"
#include "value.h"

#include <cassert>
#include <ctime>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace jinja {

struct statement;
using statement_ptr = std::unique_ptr<statement>;
using statements    = std::vector<statement_ptr>;

// Helpers for dynamic casting and type checking
template <typename T>
struct extract_pointee_unique {
    using type = T;
};

template <typename U>
struct extract_pointee_unique<std::unique_ptr<U>> {
    using type = U;
};

template <typename T>
bool is_stmt(const statement_ptr& ptr) {
    return dynamic_cast<const T*>(ptr.get()) != nullptr;
}

template <typename T>
T* cast_stmt(statement_ptr& ptr) {
    return dynamic_cast<T*>(ptr.get());
}

template <typename T>
const T* cast_stmt(const statement_ptr& ptr) {
    return dynamic_cast<const T*>(ptr.get());
}

// End Helpers



// for visiting AST nodes
// function signature: void(bool is_leaf, statement * node, pair of <label, children>)
using visitor_pair = std::pair<std::string, std::vector<statement*>>;
using visitor_fn   = std::function<void(bool, statement*, std::vector<visitor_pair>)>;

// What {% break %} and {% continue %} ask of the loop around them.
enum class loop_control { none, skip, stop };

struct context {
    std::shared_ptr<std::string>
        src;                  // for debugging; use shared_ptr to avoid copying on scope creation
    std::time_t current_time; // for functions that need current time

    std::function<void()> checkpoint;

    visitor_fn visitor;

    // Set by {% break %} and {% continue %}: the statements up to their loop stop at once, and the
    // loop clears it.
    loop_control control = loop_control::none;

    // Where the render started on the stack. Macros that call themselves without an end, or once
    // for each level of a deeply nested value, end in an error instead of a stack overflow.
    const char* stack_base = nullptr;

    // Where the render notes the statement that failed, for its error message.
    const statement** failed = nullptr;

    // src is optional, used for error reporting
    context(std::string src = "") : src(std::make_shared<std::string>(std::move(src))) {
        env               = mk_val<value_object>();
        env->has_builtins = false; // context object has no builtins
        env->insert("true", mk_val<value_bool>(true));
        env->insert("True", mk_val<value_bool>(true));
        env->insert("false", mk_val<value_bool>(false));
        env->insert("False", mk_val<value_bool>(false));
        env->insert("none", mk_val<value_none>());
        env->insert("None", mk_val<value_none>());
        current_time = std::time(nullptr);
    }

    ~context() = default;

    // Keep macro definition scopes alive for this render. Callables refer back weakly,
    // so an environment containing its own macro does not form an ownership cycle.
    std::weak_ptr<value_object_t> capture_scope() {
        captured_scopes->push_back(env);
        return env;
    }

    context(const context& caller, const std::weak_ptr<value_object_t>& lexical_scope) : context() {
        const auto scope = lexical_scope.lock();
        if (!scope) throw std::runtime_error("macro definition scope has expired");
        for (const auto& pair : scope->as_ordered_object()) set_val(pair.first, pair.second);
        current_time    = caller.current_time;
        checkpoint      = caller.checkpoint;
        src             = caller.src;
        stack_base      = caller.stack_base;
        failed          = caller.failed;
        captured_scopes = caller.captured_scopes;
    }

    context(const context& parent) : context() {
        // inherit variables (for example, when entering a new scope)
        auto& pvar = parent.env->as_ordered_object();
        for (const auto& pair : pvar) { set_val(pair.first, pair.second); }
        current_time    = parent.current_time;
        checkpoint      = parent.checkpoint;
        src             = parent.src;
        stack_base      = parent.stack_base;
        failed          = parent.failed;
        captured_scopes = parent.captured_scopes;
    }

    value get_val(const std::string& name) {
        value default_val = mk_val<value_undefined>(name);
        return env->at(name, default_val);
    }

    void set_val(const std::string& name, const value& val) { env->insert(name, val); }

    void set_val(const value& name, const value& val) { env->insert(name, val); }

    void print_vars() const { printf("Context Variables:\n%s\n", value_to_json(env, 2).c_str()); }

private:
    value_object env;
    std::shared_ptr<std::vector<value_object>> captured_scopes =
        std::make_shared<std::vector<value_object>>();
};

// utils for visiting AST nodes
static std::vector<statement*> stmts_to_ptr(const statements& stmts) {
    std::vector<statement*> children;
    for (const auto& stmt : stmts) { children.push_back(stmt.get()); }
    return children;
}

/**
 * Base class for all nodes in the AST.
 */
struct statement {
    size_t pos; // position in source, for debugging
    virtual ~statement() = default;

    virtual std::string type() const { return "Statement"; }

    virtual void visit(context& ctx) { ctx.visitor(true, this, {}); }

    // execute_impl must be overridden by derived classes
    virtual value execute_impl(context&) { throw_exec_error(); }

    // execute is the public method to execute a statement
    value execute(context&);

private:
    [[noreturn]] void throw_exec_error() const {
        throw std::runtime_error("cannot exec " + type());
    }
};

// Type Checking Utilities

template <typename T>
static void chk_type(const statement_ptr& ptr) {
    if (!ptr) return; // Allow null for optional fields
    assert(dynamic_cast<T*>(ptr.get()) != nullptr);
}

template <typename T, typename U>
static void chk_type(const statement_ptr& ptr) {
    if (!ptr) return;
    assert(dynamic_cast<T*>(ptr.get()) != nullptr || dynamic_cast<U*>(ptr.get()) != nullptr);
}

// Base Types

/**
 * Expressions will result in a value at runtime (unlike statements).
 */
struct expression : public statement {
    std::string type() const override { return "Expression"; }
};

struct output_statement : public statement {
    statement_ptr operand;

    explicit output_statement(statement_ptr&& operand) : operand(std::move(operand)) {}

    std::string type() const override { return "Output"; }

    value execute_impl(context& ctx) override {
        const auto result = operand->execute(ctx);
        return mk_val<value_string>(result->as_string());
    }

    void visit(context& ctx) override { ctx.visitor(false, this, {{"operand", {operand.get()}}}); }
};

// Statements

struct program : public statement {
    statements body;

    program() = default;

    explicit program(statements&& body) : body(std::move(body)) {}

    std::string type() const override { return "Program"; }

    [[noreturn]] value execute_impl(context&) override {
        throw std::runtime_error("Cannot execute program directly, use jinja::runtime instead");
    }

    void visit(context& ctx) override { ctx.visitor(false, this, {{"body", stmts_to_ptr(body)}}); }
};

struct if_statement : public statement {
    statement_ptr test;
    statements body;
    statements alternate;

    if_statement(statement_ptr&& test, statements&& body, statements&& alternate)
        : test(std::move(test)), body(std::move(body)), alternate(std::move(alternate)) {
        chk_type<expression>(this->test);
    }

    std::string type() const override { return "If"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this,
                    {{"test", {test.get()}},
                     {"body", stmts_to_ptr(body)},
                     {"alternate", stmts_to_ptr(alternate)}});
    }
};

struct identifier;
struct tuple_literal;

/**
 * Loop over each item in a sequence
 * https://jinja.palletsprojects.com/en/3.0.x/templates/#for
 */
struct for_statement : public statement {
    statement_ptr loopvar; // Identifier | TupleLiteral
    statement_ptr iterable;
    statement_ptr test; // of `for x in items if test`, or null
    statements body;
    statements default_block; // if no iteration took place

    for_statement(statement_ptr&& loopvar, statement_ptr&& iterable, statement_ptr&& test,
                  statements&& body, statements&& default_block);

    std::string type() const override { return "For"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this,
                    {{"loopvar", {loopvar.get()}},
                     {"iterable", {iterable.get()}},
                     {"test", {test.get()}},
                     {"body", stmts_to_ptr(body)},
                     {"default_block", stmts_to_ptr(default_block)}});
    }

private:
    // Whether the body names `loop`. A body that does not gets no loop object.
    bool body_uses_loop = true;
    // Whether it asks for more than the iterations so far (`loop.last`, `loop.length`).
    bool body_looks_ahead = true;
    // The variables that the body assigns. Each iteration starts without the last one's.
    std::vector<std::string> body_assigns;
    std::vector<std::string> default_assigns; // the same of {% else %}, which has its own scope
};

// {% break %} and {% continue %}
struct loop_control_statement : public statement {
    loop_control control;

    explicit loop_control_statement(loop_control control) : control(control) {}

    std::string type() const override {
        return control == loop_control::stop ? "Break" : "Continue";
    }

    value execute_impl(context& ctx) override {
        ctx.control = control;
        return mk_val<value_undefined>();
    }
};

// do nothing
struct noop_statement : public statement {
    std::string type() const override { return "Noop"; }

    value execute_impl(context&) override { return mk_val<value_undefined>(); }
};

struct set_statement : public statement {
    statement_ptr assignee;
    statement_ptr val;
    statements filters; // of a block, `{% set x | trim %}`, in their order
    statements body;

    set_statement(statement_ptr&& assignee, statement_ptr&& value, statements&& filters,
                  statements&& body);

    std::string type() const override { return "Set"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this,
                    {{"assignee", {assignee.get()}},
                     {"value", {val.get()}},
                     {"filters", stmts_to_ptr(filters)},
                     {"body", stmts_to_ptr(body)}});
    }

private:
    std::vector<std::string> body_assigns; // the block's own variables
};

struct macro_statement : public statement {
    statement_ptr name;
    statements args;
    statements body;

    macro_statement(statement_ptr&& name, statements&& args, statements&& body)
        : name(std::move(name)), args(std::move(args)), body(std::move(body)) {
        chk_type<identifier>(this->name);
        for (const auto& arg : this->args) chk_type<expression>(arg);
    }

    std::string type() const override { return "Macro"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(
            false, this,
            {{"name", {name.get()}}, {"args", stmts_to_ptr(args)}, {"body", stmts_to_ptr(body)}});
    }
};

struct comment_statement : public statement {
    std::string val;

    explicit comment_statement(const std::string& v) : val(v) {}

    std::string type() const override { return "Comment"; }

    value execute_impl(context&) override { return mk_val<value_undefined>(); }
};

// Expressions

// Represents an omitted expression in a computed member, e.g. `a[]`.
struct blank_expression : public expression {
    std::string type() const override { return "BlankExpression"; }

    value execute_impl(context&) override { return mk_val<value_undefined>(); }
};

struct member_expression : public expression {
    statement_ptr object;
    statement_ptr property;
    bool computed; // true if obj[expr] and false if obj.prop

    member_expression(statement_ptr&& object, statement_ptr&& property, bool computed)
        : object(std::move(object)), property(std::move(property)), computed(computed) {
        chk_type<expression>(this->object);
        chk_type<expression>(this->property);
    }

    std::string type() const override { return "MemberExpression"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"object", {object.get()}}, {"property", {property.get()}}});
    }
};

struct call_expression : public expression {
    statement_ptr callee;
    statements args;

    call_expression(statement_ptr&& callee, statements&& args)
        : callee(std::move(callee)), args(std::move(args)) {
        chk_type<expression>(this->callee);
        for (const auto& arg : this->args) chk_type<expression>(arg);
    }

    std::string type() const override { return "CallExpression"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"callee", {callee.get()}}, {"args", stmts_to_ptr(args)}});
    }
};

/**
 * Represents a user-defined variable or symbol in the template.
 */
struct identifier : public expression {
    std::string val;

    explicit identifier(const std::string& val) : val(val) {}

    std::string type() const override { return "Identifier"; }

    value execute_impl(context& ctx) override;
};

// Literals

struct integer_literal : public expression {
    int64_t val;

    explicit integer_literal(int64_t val) : val(val) {}

    std::string type() const override { return "IntegerLiteral"; }

    value execute_impl(context&) override { return mk_val<value_int>(val); }
};

struct float_literal : public expression {
    double val;

    explicit float_literal(double val) : val(val) {}

    std::string type() const override { return "FloatLiteral"; }

    value execute_impl(context&) override { return mk_val<value_float>(val); }
};

struct string_literal : public expression {
    std::string val;

    explicit string_literal(const std::string& val) : val(val) {}

    std::string type() const override { return "StringLiteral"; }

    value execute_impl(context&) override { return mk_val<value_string>(val); }
};

struct array_literal : public expression {
    statements val;

    explicit array_literal(statements&& val) : val(std::move(val)) {
        for (const auto& item : this->val) chk_type<expression>(item);
    }

    std::string type() const override { return "ArrayLiteral"; }

    value execute_impl(context& ctx) override {
        auto arr = mk_val<value_array>();
        for (const auto& item_stmt : val) { arr->push_back(item_stmt->execute(ctx)); }
        return arr;
    }

    void visit(context& ctx) override { ctx.visitor(false, this, {{"val", stmts_to_ptr(val)}}); }
};

struct tuple_literal : public expression {
    statements val;

    explicit tuple_literal(statements&& val) : val(std::move(val)) {
        for (const auto& item : this->val) chk_type<expression>(item);
    }

    std::string type() const override { return "TupleLiteral"; }

    value execute_impl(context& ctx) override {
        auto arr = mk_val<value_array>();
        for (const auto& item_stmt : val) { arr->push_back(item_stmt->execute(ctx)); }
        return mk_val<value_tuple>(std::move(arr->as_array()));
    }

    void visit(context& ctx) override { ctx.visitor(false, this, {{"val", stmts_to_ptr(val)}}); }
};

struct object_literal : public expression {
    std::vector<std::pair<statement_ptr, statement_ptr>> val;

    explicit object_literal(std::vector<std::pair<statement_ptr, statement_ptr>>&& val)
        : val(std::move(val)) {
        for (const auto& pair : this->val) {
            chk_type<expression>(pair.first);
            chk_type<expression>(pair.second);
        }
    }

    std::string type() const override { return "ObjectLiteral"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        std::vector<statement*> keys, values;
        for (const auto& [key, item] : val) {
            keys.push_back(key.get());
            values.push_back(item.get());
        }
        ctx.visitor(false, this, {{"keys", keys}, {"values", values}});
    }
};

// Complex Expressions

enum class operation {
    logical_and,
    logical_or,
    equal,
    not_equal,
    less,
    less_equal,
    greater,
    greater_equal,
    in,
    not_in,
    add,
    subtract,
    multiply,
    divide,
    floor_divide,
    modulo,
    power,
    concatenate,
};

// `left op right` for the operators between numbers, strings and arrays, with Python's results.
value arithmetic(operation op, const value& left, const value& right);

/**
 * An operation with two sides, separated by an operator.
 * Note: Either side can be a Complex Expression, with order
 * of operations being determined by the operator.
 */
struct binary_expression : public expression {
    operation op;
    statement_ptr left;
    statement_ptr right;

    binary_expression(const token& op, statement_ptr&& left, statement_ptr&& right);

    std::string type() const override { return "BinaryExpression"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"left", {left.get()}}, {"right", {right.get()}}});
    }
};

/**
 * One comparison or membership test, or a chain of them: `1 < x <= 5` is `1 < x and x <= 5` with x
 * evaluated once.
 */
struct comparison_expression : public expression {
    statement_ptr first;
    std::vector<std::pair<operation, statement_ptr>> rest;

    comparison_expression(statement_ptr&& first,
                          std::vector<std::pair<token, statement_ptr>>&& rest);

    std::string type() const override { return "ComparisonExpression"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        std::vector<statement*> operands;
        for (const auto& [_, operand] : rest) operands.push_back(operand.get());
        ctx.visitor(false, this, {{"first", {first.get()}}, {"rest", operands}});
    }
};

/**
 * An operation with two sides, separated by the | operator.
 * Operator precedence: https://github.com/pallets/jinja/issues/379#issuecomment-168076202
 */
struct filter_expression : public expression {
    statement_ptr operand;
    statement_ptr filter;

    filter_expression(statement_ptr&& operand, statement_ptr&& filter)
        : operand(std::move(operand)), filter(std::move(filter)) {
        chk_type<expression>(this->operand);
        chk_type<identifier, call_expression>(this->filter);
    }

    std::string type() const override { return "FilterExpression"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"operand", {operand.get()}}, {"filter", {filter.get()}}});
    }
};

struct filter_statement : public statement {
    statement_ptr filter;
    statements body;

    filter_statement(statement_ptr&& filter, statements&& body);

    std::string type() const override { return "FilterStatement"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"filter", {filter.get()}}, {"body", stmts_to_ptr(body)}});
    }

private:
    std::vector<std::string> body_assigns; // the block's own variables
};

/**
 * An operation which filters a sequence of objects by applying a test to each object,
 * and only selecting the objects with the test succeeding.
 *
 * It may also be used as a shortcut for a ternary operator.
 */
struct select_expression : public expression {
    statement_ptr lhs;
    statement_ptr test;

    select_expression(statement_ptr&& lhs, statement_ptr&& test)
        : lhs(std::move(lhs)), test(std::move(test)) {
        chk_type<expression>(this->lhs);
        chk_type<expression>(this->test);
    }

    std::string type() const override { return "SelectExpression"; }

    value execute_impl(context& ctx) override {
        auto predicate = test->execute_impl(ctx);
        if (!predicate->as_bool()) { return mk_val<value_undefined>(); }
        return lhs->execute_impl(ctx);
    }

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"lhs", {lhs.get()}}, {"test", {test.get()}}});
    }
};

/**
 * An operation with two sides, separated by the "is" operator.
 * NOTE: "value is something" translates to function call "test_is_something(value)"
 */
struct test_expression : public expression {
    statement_ptr operand;
    bool negate;
    statement_ptr test;

    test_expression(statement_ptr&& operand, bool negate, statement_ptr&& test)
        : operand(std::move(operand)), negate(negate), test(std::move(test)) {
        chk_type<expression>(this->operand);
        chk_type<identifier, call_expression>(this->test);
    }

    std::string type() const override { return "TestExpression"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"operand", {operand.get()}}, {"test", {test.get()}}});
    }
};

/**
 * An operation with one side (operator on the left).
 */
struct unary_expression : public expression {
    token op;
    statement_ptr argument;

    unary_expression(token op, statement_ptr&& argument)
        : op(std::move(op)), argument(std::move(argument)) {
        chk_type<expression>(this->argument);
    }

    std::string type() const override { return "UnaryExpression"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"argument", {argument.get()}}});
    }
};

struct slice_expression : public expression {
    statement_ptr start_expr;
    statement_ptr stop_expr;
    statement_ptr step_expr;

    slice_expression(statement_ptr&& start_expr, statement_ptr&& stop_expr,
                     statement_ptr&& step_expr)
        : start_expr(std::move(start_expr)), stop_expr(std::move(stop_expr)),
          step_expr(std::move(step_expr)) {
        chk_type<expression>(this->start_expr);
        chk_type<expression>(this->stop_expr);
        chk_type<expression>(this->step_expr);
    }

    std::string type() const override { return "SliceExpression"; }

    [[noreturn]] value execute_impl(context&) override {
        throw std::runtime_error("must be handled by MemberExpression");
    }

    void visit(context& ctx) override {
        ctx.visitor(false, this,
                    {{"start_expr", {start_expr.get()}},
                     {"stop_expr", {stop_expr.get()}},
                     {"step_expr", {step_expr.get()}}});
    }
};

struct keyword_argument_expression : public expression {
    statement_ptr key;
    statement_ptr val;

    keyword_argument_expression(statement_ptr&& key, statement_ptr&& val)
        : key(std::move(key)), val(std::move(val)) {
        chk_type<identifier>(this->key);
        chk_type<expression>(this->val);
    }

    std::string type() const override { return "KeywordArgumentExpression"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"key", {key.get()}}, {"val", {val.get()}}});
    }
};

// *argument in a call, or **argument, whose entries are keyword arguments
struct spread_expression : public expression {
    statement_ptr argument;
    bool keywords;

    spread_expression(statement_ptr&& argument, bool keywords)
        : argument(std::move(argument)), keywords(keywords) {
        chk_type<expression>(this->argument);
    }

    std::string type() const override { return "SpreadExpression"; }

    void visit(context& ctx) override {
        ctx.visitor(false, this, {{"argument", {argument.get()}}});
    }
};

struct call_statement : public statement {
    statement_ptr call;
    statements caller_args;
    statements body;

    call_statement(statement_ptr&& call, statements&& caller_args, statements&& body)
        : call(std::move(call)), caller_args(std::move(caller_args)), body(std::move(body)) {
        chk_type<call_expression>(this->call);
        for (const auto& arg : this->caller_args) chk_type<expression>(arg);
    }

    std::string type() const override { return "CallStatement"; }

    value execute_impl(context& ctx) override;

    void visit(context& ctx) override {
        ctx.visitor(false, this,
                    {{"call", {call.get()}},
                     {"caller_args", stmts_to_ptr(caller_args)},
                     {"body", stmts_to_ptr(body)}});
    }
};

struct ternary_expression : public expression {
    statement_ptr condition;
    statement_ptr true_expr;
    statement_ptr false_expr;

    ternary_expression(statement_ptr&& condition, statement_ptr&& true_expr,
                       statement_ptr&& false_expr)
        : condition(std::move(condition)), true_expr(std::move(true_expr)),
          false_expr(std::move(false_expr)) {
        chk_type<expression>(this->condition);
        chk_type<expression>(this->true_expr);
        chk_type<expression>(this->false_expr);
    }

    std::string type() const override { return "Ternary"; }

    value execute_impl(context& ctx) override {
        value cond_val = condition->execute(ctx);
        if (cond_val->as_bool()) {
            return true_expr->execute(ctx);
        } else {
            return false_expr->execute(ctx);
        }
    }

    void visit(context& ctx) override {
        ctx.visitor(false, this,
                    {{"condition", {condition.get()}},
                     {"true_expr", {true_expr.get()}},
                     {"false_expr", {false_expr.get()}}});
    }
};

struct raised_exception : public std::exception {
    std::string message;

    raised_exception(const std::string& msg) : message(msg) {}

    const char* what() const noexcept override { return message.c_str(); }
};

//////////////////////

// object[key]: an item, or else the method of that name, or undefined. As in Python, an object's
// own key wins over a method here, and the method wins in object.key.
value get_item(const value& object, const value& key);

// Whether {{ x|name }} is a filter, that filter on `input`, and the test {{ x is name }}. `args`
// holds what the parentheses do.
bool is_filter(const std::string& name);
value apply_filter(std::string name, value input, const func_args& args);
bool apply_test(const std::string& name, const value& input, const func_args& args);

struct runtime {
    context& ctx;

    explicit runtime(context& ctx) : ctx(ctx) {}

    // What the program prints.
    value_string execute(const program& prog);

    static std::string debug_dump_program(const program& prog, const std::string& src);
};

} // namespace jinja

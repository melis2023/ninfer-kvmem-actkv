#pragma once

#include <nlohmann/json.hpp>

namespace ninfer::text {

// The levels a schema may nest, those behind its references included, and the groups of a pattern.
// The compiler walks both by recursion on the stack of the request's thread, 1 MiB on Windows,
// where chains of 1,200 levels and of 5,000 groups ended the process.
inline constexpr int kMaxSchemaNesting = 256;

// Throws std::invalid_argument for a schema that nests more. A schema that several references name,
// a recursive one among them, counts once on a path.
void refuse_deep_schema(const nlohmann::ordered_json& schema);

// `schema` in the forms that the grammar compiler enforces. Generators of schemas (Pydantic, zod,
// schemars, OpenAPI tools) write the same constraints in others:
//
// - a list of types beside values or bounds of one of them (`["integer", "null"]`, `minimum`)
//   becomes an `anyOf` of the types, and values of a type that is not listed leave `enum`;
// - `oneOf` becomes `anyOf` where no value can meet two branches: by their types, their constants,
//   or an object's property that tells them apart. The property that `discriminator` names is
//   required in each branch;
// - `allOf` of one schema becomes that schema;
// - `nullable: true` adds the type "null";
// - keywords that assert nothing leave (`deprecated`, `x-...`), and so does a `format` that is an
//   annotation there: of a number, unknown, or beside a pattern or a length that it does not
//   keep by itself.
//
// Every value of the result is one of `schema`, and no other is lost but an object without its
// discriminator. A form that cannot be rewritten so stays as it is. References that lead into
// another node than a definition get a definition of their own.
[[nodiscard]] nlohmann::ordered_json rewrite_schema_forms(nlohmann::ordered_json schema);

// How far a value meets a schema: Unknown where a pattern or a format decides.
enum class SchemaFit { No, Unknown, Yes };

// `value` against `schema`, a part of `root` in the forms of rewrite_schema_forms, both strict: an
// object has no property that its schema does not declare.
[[nodiscard]] SchemaFit fits_schema(const nlohmann::ordered_json& value,
                                    const nlohmann::ordered_json& schema,
                                    const nlohmann::ordered_json& root, int depth = 128);

// Whether both are the same JSON value: numbers by value, objects in any order of their keys.
[[nodiscard]] bool same_json_value(const nlohmann::ordered_json& left,
                                   const nlohmann::ordered_json& right);

} // namespace ninfer::text

#include "spirv_reflect.hpp"

#include <algorithm>
#include <array>
#include <optional>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

namespace mosaic::cook {

namespace {

constexpr u32 kSpirvMagic = 0x07230203u;
constexpr u32 kSpirvOpName = 5u;
constexpr u32 kSpirvOpEntryPoint = 15u;
constexpr u32 kSpirvOpExecutionMode = 16u;
constexpr u32 kSpirvOpTypeInt = 21u;
constexpr u32 kSpirvOpTypeFloat = 22u;
constexpr u32 kSpirvOpTypeVector = 23u;
constexpr u32 kSpirvOpTypeMatrix = 24u;
constexpr u32 kSpirvOpTypeArray = 28u;
constexpr u32 kSpirvOpTypeRuntimeArray = 29u;
constexpr u32 kSpirvOpTypeStruct = 30u;
constexpr u32 kSpirvOpTypePointer = 32u;
constexpr u32 kSpirvOpConstant = 43u;
constexpr u32 kSpirvOpVariable = 59u;
constexpr u32 kSpirvOpDecorate = 71u;
constexpr u32 kSpirvOpMemberDecorate = 72u;

constexpr u32 kSpirvExecModeLocalSize = 17u;

constexpr u32 kSpirvDecBlock = 2u;
constexpr u32 kSpirvDecBufferBlock = 3u;
constexpr u32 kSpirvDecRowMajor = 4u;
constexpr u32 kSpirvDecArrayStride = 6u;
constexpr u32 kSpirvDecMatrixStride = 7u;
constexpr u32 kSpirvDecBinding = 33u;
constexpr u32 kSpirvDecDescriptorSet = 34u;
constexpr u32 kSpirvDecOffset = 35u;

constexpr u32 kSpirvStorageUniformConstant = 0u;
constexpr u32 kSpirvStorageUniform = 2u;
constexpr u32 kSpirvStoragePushConstant = 9u;
constexpr u32 kSpirvStorageStorageBuffer = 12u;

/* Bounds on type sizing, far above anything a portable shader block can reach. */
constexpr u32 kMaxTypeDepth = 32u;
constexpr u32 kMaxTypeSizeWork = 65536u;
constexpr u64 kMaxBlockBytes = 1ull << 30u;

struct TypeInfo {
  u32 opcode = 0;
  std::vector<u32> operands;
};

struct MemberLayout {
  std::optional<u32> offset;
  u32 matrix_stride = 0u;
  bool row_major = false;
};

struct SizeMemoKey {
  u32 type_id = 0u;
  u32 matrix_stride = 0u;
  bool row_major = false;

  bool operator==(const SizeMemoKey &other) const noexcept = default;
};

struct SizeMemoKeyHash {
  [[nodiscard]] std::size_t operator()(const SizeMemoKey &k) const noexcept {
    const std::size_t h1 =
        std::hash<u64>{}((static_cast<u64>(k.type_id) << 32u) | static_cast<u64>(k.matrix_stride));
    const std::size_t h2 = std::hash<bool>{}(k.row_major);
    return h1 ^ (h2 << 1u);
  }
};

struct TypeTable {
  std::unordered_map<u32, TypeInfo> types;
  std::unordered_map<u32, u32> constants;
  std::unordered_map<u32, u32> array_strides;
  std::unordered_map<u64, MemberLayout> members;
  mutable std::unordered_map<SizeMemoKey, std::optional<u64>, SizeMemoKeyHash> size_cache;

  [[nodiscard]] static u64 MemberKey(u32 type_id, u32 member) noexcept {
    return (static_cast<u64>(type_id) << 32u) | member;
  }

  /* Bytes from the start of a value of type_id to the end of its last scalar, or nullopt when the
   * layout is not fully described (runtime arrays, specialization-sized arrays). */
  [[nodiscard]] std::optional<u64> Size(u32 type_id, const MemberLayout &layout, u32 depth) const {
    u32 work_remaining = kMaxTypeSizeWork;
    return SizeImpl(type_id, layout, depth, work_remaining);
  }

  [[nodiscard]] std::optional<u64> SizeImpl(u32 type_id, const MemberLayout &layout, u32 depth,
                                            u32 &work_remaining) const {
    const auto it = types.find(type_id);
    if (it == types.end() || depth > kMaxTypeDepth || work_remaining == 0u) {
      return std::nullopt;
    }
    --work_remaining;

    const SizeMemoKey memo_key{type_id, layout.matrix_stride, layout.row_major};
    if (const auto cached = size_cache.find(memo_key); cached != size_cache.end()) {
      return cached->second;
    }

    const std::vector<u32> &ops = it->second.operands;
    u64 size = 0u;
    switch (it->second.opcode) {
    case kSpirvOpTypeInt:
    case kSpirvOpTypeFloat:
      if (ops.empty()) {
        size_cache.emplace(memo_key, std::nullopt);
        return std::nullopt;
      }
      size = ops[0] / 8u;
      break;
    case kSpirvOpTypeVector: {
      if (ops.size() < 2u) {
        size_cache.emplace(memo_key, std::nullopt);
        return std::nullopt;
      }
      const auto component = SizeImpl(ops[0], layout, depth + 1u, work_remaining);
      if (!component || ops[1] > 16u) {
        size_cache.emplace(memo_key, std::nullopt);
        return std::nullopt;
      }
      size = *component * ops[1];
      break;
    }
    case kSpirvOpTypeMatrix: {
      if (ops.size() < 2u) {
        size_cache.emplace(memo_key, std::nullopt);
        return std::nullopt;
      }
      const auto column = types.find(ops[0]);
      if (column == types.end() || column->second.operands.size() < 2u ||
          layout.matrix_stride == 0u) {
        size_cache.emplace(memo_key, std::nullopt);
        return std::nullopt;
      }
      const u32 count = layout.row_major ? column->second.operands[1] : ops[1];
      size = static_cast<u64>(layout.matrix_stride) * count;
      break;
    }
    case kSpirvOpTypeArray: {
      if (ops.size() < 2u) {
        size_cache.emplace(memo_key, std::nullopt);
        return std::nullopt;
      }
      const auto length = constants.find(ops[1]);
      const auto stride = array_strides.find(type_id);
      if (length == constants.end() || stride == array_strides.end()) {
        size_cache.emplace(memo_key, std::nullopt);
        return std::nullopt;
      }
      size = static_cast<u64>(stride->second) * length->second;
      break;
    }
    case kSpirvOpTypeStruct:
      for (std::size_t m = 0u; m < ops.size(); ++m) {
        const auto member = members.find(MemberKey(type_id, static_cast<u32>(m)));
        if (member == members.end() || !member->second.offset) {
          size_cache.emplace(memo_key, std::nullopt);
          return std::nullopt;
        }
        const auto member_size = SizeImpl(ops[m], member->second, depth + 1u, work_remaining);
        if (!member_size) {
          size_cache.emplace(memo_key, std::nullopt);
          return std::nullopt;
        }
        size = std::max(size, *member->second.offset + *member_size);
      }
      break;
    default:
      size_cache.emplace(memo_key, std::nullopt);
      return std::nullopt;
    }
    if (size > kMaxBlockBytes) {
      size_cache.emplace(memo_key, std::nullopt);
      return std::nullopt;
    }
    size_cache.emplace(memo_key, size);
    return size;
  }

  /* Strips the array wrappers of a bindless table down to the element type. */
  [[nodiscard]] u32 ElementType(u32 type_id) const {
    for (u32 depth = 0u; depth <= kMaxTypeDepth; ++depth) {
      const auto it = types.find(type_id);
      if (it == types.end() || it->second.operands.empty() ||
          (it->second.opcode != kSpirvOpTypeArray &&
           it->second.opcode != kSpirvOpTypeRuntimeArray)) {
        break;
      }
      type_id = it->second.operands[0];
    }
    return type_id;
  }
};

/* Slang suffixes emitted struct names with the layout rule it applied. */
[[nodiscard]] std::string_view SourceStructName(std::string_view name) noexcept {
  for (const std::string_view suffix : {"_natural", "_std140", "_std430", "_scalar"}) {
    if (name.ends_with(suffix)) {
      return name.substr(0u, name.size() - suffix.size());
    }
  }
  return name;
}

[[nodiscard]] std::string SpirvExecutionModelName(u32 model) {
  switch (model) {
  case 0:
    return "Vertex";
  case 1:
    return "TessellationControl";
  case 2:
    return "TessellationEvaluation";
  case 3:
    return "Geometry";
  case 4:
    return "Fragment";
  case 5:
    return "GLCompute";
  case 6:
    return "Kernel";
  case 5267:
    return "TaskNV";
  case 5268:
    return "MeshNV";
  case 5313:
    return "RayGenerationKHR";
  case 5314:
    return "IntersectionKHR";
  case 5315:
    return "AnyHitKHR";
  case 5316:
    return "ClosestHitKHR";
  case 5317:
    return "MissKHR";
  case 5318:
    return "CallableKHR";
  case 5364:
    return "TaskEXT";
  case 5365:
    return "MeshEXT";
  default:
    return "Unknown(" + std::to_string(model) + ")";
  }
}

[[nodiscard]] std::string SpirvStorageClassName(u32 storage_class) {
  switch (storage_class) {
  case kSpirvStorageUniformConstant:
    return "UniformConstant";
  case kSpirvStorageUniform:
    return "Uniform";
  case kSpirvStoragePushConstant:
    return "PushConstant";
  case kSpirvStorageStorageBuffer:
    return "StorageBuffer";
  default:
    return "StorageClass(" + std::to_string(storage_class) + ")";
  }
}

[[nodiscard]] u32 ReadLe32(std::span<const u8> bytes, std::size_t byte_offset) noexcept {
  return static_cast<u32>(bytes[byte_offset]) | (static_cast<u32>(bytes[byte_offset + 1]) << 8u) |
         (static_cast<u32>(bytes[byte_offset + 2]) << 16u) |
         (static_cast<u32>(bytes[byte_offset + 3]) << 24u);
}

[[nodiscard]] bool ReadSpirvLiteralString(const std::vector<u32> &words, std::size_t start_word,
                                          std::size_t end_word, std::string &out_str,
                                          std::size_t &out_last_word) {
  out_str.clear();
  for (std::size_t w = start_word; w < end_word; ++w) {
    const u32 word = words[w];
    for (u32 b = 0u; b < 4u; ++b) {
      const char ch = static_cast<char>((word >> (b * 8u)) & 0xFFu);
      if (ch == '\0') {
        out_last_word = w;
        return true;
      }
      out_str.push_back(ch);
    }
  }
  return false;
}

} /* namespace */

Result<std::string> ReflectSpirv(std::span<const u8> bytes) {
  const auto fail = [](std::string message) {
    return std::unexpected(Error{ErrorCategory::ParseFailure, std::move(message)});
  };
  if (bytes.size() < 20u || (bytes.size() % 4u) != 0u) {
    return fail("invalid SPIR-V size (" + std::to_string(bytes.size()) +
                " bytes; must be >= 20 and a multiple of 4)");
  }

  const std::size_t word_count_total = bytes.size() / 4u;
  std::vector<u32> words(word_count_total);
  for (std::size_t i = 0; i < word_count_total; ++i) {
    words[i] = ReadLe32(bytes, i * 4u);
  }

  if (words[0] != kSpirvMagic) {
    std::ostringstream oss;
    oss << std::hex << words[0];
    return fail("invalid SPIR-V magic 0x" + oss.str() + " (expected 0x07230203)");
  }

  const u32 version_word = words[1];
  const u32 version_major = (version_word >> 16u) & 0xFFu;
  const u32 version_minor = (version_word >> 8u) & 0xFFu;
  const u32 generator = words[2];
  const u32 bound = words[3];
  const u32 schema = words[4];

  struct EntryPointInfo {
    u32 exec_model = 0;
    u32 id = 0;
    std::string name;
    std::vector<u32> interface_ids;
  };

  struct VariableInfo {
    u32 id = 0;
    u32 result_type_id = 0;
    u32 storage_class = 0;
  };

  std::vector<EntryPointInfo> parsed_entry_points;
  std::unordered_map<u32, std::string> names;
  std::unordered_map<u32, u32> descriptor_sets;
  std::unordered_map<u32, u32> bindings_map;
  std::unordered_set<u32> block_ids;
  std::unordered_map<u32, u32> pointer_pointee;
  std::unordered_map<u32, std::array<u32, 3>> local_sizes;
  std::vector<VariableInfo> variables;
  TypeTable table;

  std::size_t idx = 5u;
  while (idx < word_count_total) {
    const u32 header = words[idx];
    const u32 word_count = header >> 16u;
    const u32 opcode = header & 0xFFFFu;

    if (word_count == 0u || idx + word_count > word_count_total) {
      return fail("malformed SPIR-V instruction at word " + std::to_string(idx) +
                  " (word_count=" + std::to_string(word_count) +
                  ", total_words=" + std::to_string(word_count_total) + ")");
    }

    if (opcode == kSpirvOpName) {
      if (word_count >= 3u) {
        const u32 target_id = words[idx + 1u];
        std::string sym_name;
        std::size_t last_word = idx + 2u;
        if (ReadSpirvLiteralString(words, idx + 2u, idx + word_count, sym_name, last_word)) {
          names[target_id] = std::move(sym_name);
        }
      }
    } else if (opcode == kSpirvOpEntryPoint) {
      if (word_count < 4u) {
        return fail("truncated OpEntryPoint instruction at word " + std::to_string(idx));
      }
      EntryPointInfo ep{};
      ep.exec_model = words[idx + 1u];
      ep.id = words[idx + 2u];
      std::size_t name_end_word = idx + 3u;
      if (!ReadSpirvLiteralString(words, idx + 3u, idx + word_count, ep.name, name_end_word)) {
        return fail("unterminated OpEntryPoint name at word " + std::to_string(idx));
      }
      for (std::size_t w = name_end_word + 1u; w < idx + word_count; ++w) {
        ep.interface_ids.push_back(words[w]);
      }
      parsed_entry_points.push_back(std::move(ep));
    } else if (opcode == kSpirvOpExecutionMode) {
      if (word_count >= 6u) {
        const u32 entry_id = words[idx + 1u];
        const u32 mode = words[idx + 2u];
        if (mode == kSpirvExecModeLocalSize) {
          local_sizes[entry_id] = {words[idx + 3u], words[idx + 4u], words[idx + 5u]};
        }
      }
    } else if (opcode == kSpirvOpTypeInt || opcode == kSpirvOpTypeFloat ||
               opcode == kSpirvOpTypeVector || opcode == kSpirvOpTypeMatrix ||
               opcode == kSpirvOpTypeArray || opcode == kSpirvOpTypeRuntimeArray ||
               opcode == kSpirvOpTypeStruct) {
      if (word_count >= 2u) {
        table.types[words[idx + 1u]] = TypeInfo{
            .opcode = opcode,
            .operands =
                std::vector<u32>(words.begin() + static_cast<std::ptrdiff_t>(idx + 2u),
                                 words.begin() + static_cast<std::ptrdiff_t>(idx + word_count)),
        };
      }
    } else if (opcode == kSpirvOpConstant) {
      if (word_count >= 4u) {
        table.constants[words[idx + 2u]] = words[idx + 3u];
      }
    } else if (opcode == kSpirvOpMemberDecorate) {
      if (word_count >= 4u) {
        MemberLayout &member =
            table.members[TypeTable::MemberKey(words[idx + 1u], words[idx + 2u])];
        const u32 decoration = words[idx + 3u];
        if (decoration == kSpirvDecRowMajor) {
          member.row_major = true;
        } else if (decoration == kSpirvDecOffset && word_count >= 5u) {
          member.offset = words[idx + 4u];
        } else if (decoration == kSpirvDecMatrixStride && word_count >= 5u) {
          member.matrix_stride = words[idx + 4u];
        }
      }
    } else if (opcode == kSpirvOpTypePointer) {
      if (word_count >= 4u) {
        const u32 ptr_type_id = words[idx + 1u];
        const u32 pointee_type_id = words[idx + 3u];
        pointer_pointee[ptr_type_id] = pointee_type_id;
      }
    } else if (opcode == kSpirvOpVariable) {
      if (word_count >= 4u) {
        variables.push_back(VariableInfo{
            .id = words[idx + 2u],
            .result_type_id = words[idx + 1u],
            .storage_class = words[idx + 3u],
        });
      }
    } else if (opcode == kSpirvOpDecorate) {
      if (word_count >= 3u) {
        const u32 target_id = words[idx + 1u];
        const u32 decoration = words[idx + 2u];
        if (decoration == kSpirvDecBlock || decoration == kSpirvDecBufferBlock) {
          block_ids.insert(target_id);
        } else if (decoration == kSpirvDecBinding && word_count >= 4u) {
          bindings_map[target_id] = words[idx + 3u];
        } else if (decoration == kSpirvDecDescriptorSet && word_count >= 4u) {
          descriptor_sets[target_id] = words[idx + 3u];
        } else if (decoration == kSpirvDecArrayStride && word_count >= 4u) {
          table.array_strides[target_id] = words[idx + 3u];
        }
      }
    }

    idx += word_count;
  }

  auto resolve_name = [&](u32 var_id, u32 pointee_id) -> std::string {
    if (const auto it = names.find(var_id); it != names.end() && !it->second.empty()) {
      return it->second;
    }
    if (pointee_id != 0u) {
      if (const auto it = names.find(pointee_id); it != names.end() && !it->second.empty()) {
        return it->second;
      }
    }
    return {};
  };

  nlohmann::json entry_points = nlohmann::json::array();
  nlohmann::json top_workgroup_size = nullptr;
  for (const EntryPointInfo &ep : parsed_entry_points) {
    nlohmann::json ep_json{
        {"execution_model", SpirvExecutionModelName(ep.exec_model)},
        {"execution_model_id", ep.exec_model},
        {"id", ep.id},
        {"name", ep.name},
        {"interface_ids", ep.interface_ids},
    };
    if (const auto ls_it = local_sizes.find(ep.id); ls_it != local_sizes.end()) {
      const nlohmann::json wg =
          nlohmann::json::array({ls_it->second[0], ls_it->second[1], ls_it->second[2]});
      ep_json["workgroup_size"] = wg;
      if (top_workgroup_size.is_null()) {
        top_workgroup_size = wg;
      }
    }
    entry_points.push_back(std::move(ep_json));
  }

  if (top_workgroup_size.is_null() && !local_sizes.empty()) {
    const auto &first_ls = local_sizes.begin()->second;
    top_workgroup_size = nlohmann::json::array({first_ls[0], first_ls[1], first_ls[2]});
  }

  struct ReflectedBinding {
    u32 id = 0;
    u32 set = 0;
    u32 binding = 0;
    u32 storage_class = 0;
    bool is_block = false;
    u32 type_id = 0;
    std::string name;
  };

  struct ReflectedPushConstant {
    u32 id = 0;
    u32 type_id = 0;
    bool is_block = false;
    std::string name;
  };

  std::vector<ReflectedBinding> reflected_bindings;
  std::vector<ReflectedPushConstant> reflected_push_constants;

  for (const VariableInfo &var : variables) {
    u32 pointee_id = 0u;
    if (const auto pt_it = pointer_pointee.find(var.result_type_id);
        pt_it != pointer_pointee.end()) {
      pointee_id = pt_it->second;
    }
    const bool is_block =
        block_ids.contains(var.id) || block_ids.contains(table.ElementType(pointee_id));

    if (var.storage_class == kSpirvStoragePushConstant) {
      reflected_push_constants.push_back(ReflectedPushConstant{
          .id = var.id,
          .type_id = pointee_id != 0u ? pointee_id : var.result_type_id,
          .is_block = is_block,
          .name = resolve_name(var.id, pointee_id),
      });
      continue;
    }

    const bool is_resource_sc = var.storage_class == kSpirvStorageUniformConstant ||
                                var.storage_class == kSpirvStorageUniform ||
                                var.storage_class == kSpirvStorageStorageBuffer;
    const auto set_it = descriptor_sets.find(var.id);
    const auto bind_it = bindings_map.find(var.id);
    if (is_resource_sc || set_it != descriptor_sets.end() || bind_it != bindings_map.end()) {
      reflected_bindings.push_back(ReflectedBinding{
          .id = var.id,
          .set = (set_it != descriptor_sets.end()) ? set_it->second : 0u,
          .binding = (bind_it != bindings_map.end()) ? bind_it->second : 0u,
          .storage_class = var.storage_class,
          .is_block = is_block,
          .type_id = pointee_id,
          .name = resolve_name(var.id, pointee_id),
      });
    }
  }

  const auto describe_block = [&](nlohmann::json &out, u32 type_id) {
    const u32 element = table.ElementType(type_id);
    if (const auto it = names.find(element); it != names.end()) {
      out["type_name"] = std::string(SourceStructName(it->second));
    }
    if (const auto size = table.Size(element, MemberLayout{}, 0u)) {
      out["size"] = *size;
      return;
    }
    /* StructuredBuffer / RWStructuredBuffer wrap a single OpTypeRuntimeArray inside a block
     * struct; report the element struct's name and stride (or packed size). */
    const auto st = table.types.find(element);
    if (st == table.types.end() || st->second.opcode != kSpirvOpTypeStruct ||
        st->second.operands.size() != 1u) {
      return;
    }
    const u32 arr_id = st->second.operands[0];
    const auto arr = table.types.find(arr_id);
    if (arr == table.types.end() || arr->second.opcode != kSpirvOpTypeRuntimeArray ||
        arr->second.operands.empty()) {
      return;
    }
    const u32 elem_type = arr->second.operands[0];
    if (const auto it = names.find(elem_type); it != names.end()) {
      out["type_name"] = std::string(SourceStructName(it->second));
    }
    if (const auto stride = table.array_strides.find(arr_id); stride != table.array_strides.end()) {
      out["size"] = stride->second;
    } else if (const auto size = table.Size(elem_type, MemberLayout{}, 0u)) {
      out["size"] = *size;
    }
  };

  std::sort(reflected_bindings.begin(), reflected_bindings.end(),
            [](const ReflectedBinding &a, const ReflectedBinding &b) {
              if (a.set != b.set)
                return a.set < b.set;
              if (a.binding != b.binding)
                return a.binding < b.binding;
              return a.id < b.id;
            });

  std::sort(
      reflected_push_constants.begin(), reflected_push_constants.end(),
      [](const ReflectedPushConstant &a, const ReflectedPushConstant &b) { return a.id < b.id; });

  nlohmann::json bindings_json = nlohmann::json::array();
  for (const ReflectedBinding &b : reflected_bindings) {
    nlohmann::json binding_json{
        {"id", b.id},
        {"name", b.name},
        {"set", b.set},
        {"binding", b.binding},
        {"storage_class", SpirvStorageClassName(b.storage_class)},
        {"storage_class_id", b.storage_class},
        {"is_block", b.is_block},
    };
    if ((b.storage_class == kSpirvStorageUniform ||
         b.storage_class == kSpirvStorageStorageBuffer) &&
        b.is_block) {
      describe_block(binding_json, b.type_id);
    }
    bindings_json.push_back(std::move(binding_json));
  }

  nlohmann::json push_constants_json = nlohmann::json::array();
  for (const ReflectedPushConstant &pc : reflected_push_constants) {
    nlohmann::json push_json{
        {"id", pc.id},
        {"name", pc.name},
        {"type_id", pc.type_id},
        {"is_block", pc.is_block},
    };
    describe_block(push_json, pc.type_id);
    push_constants_json.push_back(std::move(push_json));
  }

  nlohmann::json reflection{
      {"spirv_version", std::to_string(version_major) + "." + std::to_string(version_minor)},
      {"version_major", version_major},
      {"version_minor", version_minor},
      {"generator", generator},
      {"bound", bound},
      {"schema", schema},
      {"entry_points", std::move(entry_points)},
      {"bindings", std::move(bindings_json)},
      {"push_constants", std::move(push_constants_json)},
      {"workgroup_size", std::move(top_workgroup_size)},
  };

  /* Invalid UTF-8 in symbol names is replaced, never fatal. */
  return reflection.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
}

} /* namespace mosaic::cook */

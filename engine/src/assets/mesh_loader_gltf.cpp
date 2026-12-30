/* Runtime .glb/.gltf loader on cgltf.
 *
 * Every document is untrusted. cgltf_validate assumes that offsets and sizes do
 * not overflow and that sparse indices lie inside their buffer, so the ranges
 * are checked here first; elements are then read through AccessorReader, which
 * never performs an unaligned load.
 *
 * Output conventions equal those of the source importer: right-handed Y-up,
 * glTF units, counter-clockwise front faces, top-left UV origin, column-major
 * matrices and node-global bakes for rigid meshes only. */

#include "mesh_import_internal.hpp"

#include <mosaic/assets/assets.hpp>
#include <mosaic/assets/texture_loader.hpp>
#include <mosaic/base/hash.hpp>

#define CGLTF_IMPLEMENTATION
#include <cgltf.h>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>
#include <glm/gtc/type_ptr.hpp>

#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <unordered_map>

namespace mosaic::assets::detail {
namespace {

/* Upper bounds that keep a hostile document from exhausting memory or time;
   allocation failure is fatal without exceptions. */
constexpr size_t kMaxDocumentBytes = size_t{1} << 30u;
constexpr size_t kMaxExternalBufferBytes = 512u * 1024u * 1024u;
constexpr size_t kMaxAccessorCount = size_t{1} << 26u;
constexpr size_t kMaxVertices = size_t{1} << 24u;
constexpr size_t kMaxIndices = size_t{1} << 26u;
constexpr size_t kMaxKeyframes = size_t{1} << 24u;
constexpr size_t kMaxJoints = size_t{1} << 16u;
constexpr u64 kMaxTotalPixels = 8u * kMaxImagePixels;

[[nodiscard]] std::unexpected<Error> Malformed(std::string_view what) {
  return std::unexpected(Error{ErrorCategory::ParseFailure, "glTF: " + std::string(what)});
}

[[nodiscard]] std::unexpected<Error> Unsupported(std::string_view what) {
  return std::unexpected(Error{ErrorCategory::UnsupportedFormat, "glTF: " + std::string(what)});
}

struct CgltfFree {
  void operator()(cgltf_data *data) const noexcept { cgltf_free(data); }
};

/* Parsed document plus the storage its buffers point into. */
struct Document {
  std::vector<u8> bin;
  std::vector<std::vector<u8>> external;
  std::unique_ptr<cgltf_data, CgltfFree> data;
};

[[nodiscard]] std::string JsonString(const char *raw) {
  if (raw == nullptr) {
    return {};
  }
  std::string out(raw);
  out.resize(cgltf_decode_string(out.data()));
  return out;
}

[[nodiscard]] bool IsDataUri(std::string_view uri) noexcept { return uri.starts_with("data:"); }

/* Base64 payload of a data URI and the number of bytes it decodes to. */
[[nodiscard]] Result<std::pair<const char *, size_t>> Base64Payload(const char *uri) {
  const char *comma = std::strchr(uri, ',');
  if (comma == nullptr || !std::string_view(uri, comma).ends_with(";base64")) {
    return Unsupported("data URI is not base64");
  }
  const char *payload = comma + 1;
  size_t length = std::strlen(payload);
  while (length > 0u && payload[length - 1u] == '=') {
    --length;
  }
  return std::pair<const char *, size_t>{payload, length / 4u * 3u + (length % 4u) * 3u / 4u};
}

/* Turns a relative URI into a virtual path under source.base_dir. Schemes,
   absolute paths and ".." climbing above the VFS root are rejected. */
[[nodiscard]] Result<std::string> ResolveUri(std::string_view raw, const UriSource &source) {
  std::string uri(raw);
  const size_t length = cgltf_decode_uri(uri.data());
  uri.resize(length);
  if (uri.empty() || std::strlen(uri.c_str()) != length || uri.front() == '/' ||
      uri.find(':') != std::string::npos || uri.find('\\') != std::string::npos) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                 "glTF: URI must be a relative path: '" + std::string(raw) + "'"});
  }

  std::string joined(source.base_dir);
  joined += '/';
  joined += uri;

  std::vector<std::string_view> segments;
  const std::string_view view(joined);
  for (size_t start = 0u; start <= view.size();) {
    size_t end = view.find('/', start);
    end = end == std::string_view::npos ? view.size() : end;
    const std::string_view segment = view.substr(start, end - start);
    start = end + 1u;
    if (segment.empty() || segment == ".") {
      continue;
    }
    if (segment == "..") {
      if (segments.empty()) {
        return std::unexpected(
            Error{ErrorCategory::InvalidArgument,
                  "glTF: URI escapes the asset root: '" + std::string(raw) + "'"});
      }
      segments.pop_back();
      continue;
    }
    segments.push_back(segment);
  }

  std::string out;
  for (const std::string_view segment : segments) {
    if (!out.empty()) {
      out += '/';
    }
    out += segment;
  }
  return out;
}

[[nodiscard]] bool Fits(size_t offset, size_t size, size_t capacity) noexcept {
  return offset <= capacity && size <= capacity - offset;
}

/* `count` elements of `element` bytes spaced `stride` apart lie inside `view`
   and every component is naturally aligned. */
[[nodiscard]] bool RangeInView(const cgltf_buffer_view &view, size_t offset, size_t count,
                               size_t stride, size_t element, size_t component) noexcept {
  if (count == 0u || stride == 0u || component == 0u || !Fits(offset, element, view.size)) {
    return false;
  }
  if ((view.offset + offset) % component != 0u || stride % component != 0u) {
    return false;
  }
  return count - 1u <= (view.size - offset - element) / stride;
}

[[nodiscard]] VoidResult CheckRanges(const cgltf_data &data) {
  for (size_t i = 0u; i < data.buffer_views_count; ++i) {
    const cgltf_buffer_view &view = data.buffer_views[i];
    if (view.has_meshopt_compression) {
      return Unsupported("meshopt compression is not supported");
    }
    if (view.buffer == nullptr || !Fits(view.offset, view.size, view.buffer->size)) {
      return Malformed("buffer view exceeds its buffer");
    }
  }
  for (size_t i = 0u; i < data.accessors_count; ++i) {
    const cgltf_accessor &a = data.accessors[i];
    if (a.component_type == cgltf_component_type_invalid || a.type == cgltf_type_invalid ||
        a.count == 0u || a.count > kMaxAccessorCount) {
      return Malformed("accessor has an invalid type or count");
    }
    const size_t component = cgltf_component_size(a.component_type);
    const size_t element = cgltf_calc_size(a.type, a.component_type);
    if (a.buffer_view != nullptr &&
        !RangeInView(*a.buffer_view, a.offset, a.count, a.stride, element, component)) {
      return Malformed("accessor exceeds its buffer view or is misaligned");
    }
    if (!a.is_sparse) {
      continue;
    }
    const cgltf_accessor_sparse &sparse = a.sparse;
    const auto index_type = sparse.indices_component_type;
    if (index_type != cgltf_component_type_r_8u && index_type != cgltf_component_type_r_16u &&
        index_type != cgltf_component_type_r_32u) {
      return Malformed("sparse accessor has an invalid index type");
    }
    const size_t index_size = cgltf_component_size(index_type);
    if (sparse.count > a.count || sparse.indices_buffer_view == nullptr ||
        sparse.values_buffer_view == nullptr ||
        !RangeInView(*sparse.indices_buffer_view, sparse.indices_byte_offset, sparse.count,
                     index_size, index_size, index_size) ||
        !RangeInView(*sparse.values_buffer_view, sparse.values_byte_offset, sparse.count, element,
                     element, component)) {
      return Malformed("sparse accessor exceeds its buffer views");
    }
  }
  return {};
}

[[nodiscard]] VoidResult LoadBuffers(Document &doc, const cgltf_options &options,
                                     const UriSource &source) {
  cgltf_data &data = *doc.data;
  if (data.bin != nullptr) {
    /* The chunk's alignment inside the caller's span is arbitrary. */
    const auto *bytes = static_cast<const u8 *>(data.bin);
    doc.bin.assign(bytes, bytes + data.bin_size);
    data.bin = doc.bin.data();
  }
  doc.external.reserve(data.buffers_count);
  base::StringMap<size_t> loaded_external;
  size_t external_bytes_total = 0u;
  for (size_t i = 0u; i < data.buffers_count; ++i) {
    cgltf_buffer &buffer = data.buffers[i];
    if (buffer.uri == nullptr) {
      if (i != 0u || data.bin == nullptr) {
        return Malformed("buffer has no data");
      }
      continue;
    }
    const size_t decoded_len = cgltf_decode_string(buffer.uri);
    buffer.uri[decoded_len] = '\0';
    if (std::strlen(buffer.uri) != decoded_len) {
      return Malformed("buffer URI contains embedded NUL");
    }
    if (IsDataUri(buffer.uri)) {
      MOSAIC_TRY_ASSIGN(const auto payload, Base64Payload(buffer.uri));
      if (buffer.size > payload.second) {
        return Malformed("data URI is shorter than its buffer");
      }
      continue;
    }
    MOSAIC_TRY_ASSIGN(const std::string path, ResolveUri(buffer.uri, source));
    if (source.assets == nullptr) {
      return Unsupported("external buffer needs an asset source (use LoadMesh): " + path);
    }
    if (const auto it = loaded_external.find(path); it != loaded_external.end()) {
      std::vector<u8> &cached = doc.external[it->second];
      if (cached.size() < buffer.size) {
        return Malformed("external buffer is truncated: " + path);
      }
      buffer.data = cached.data();
      buffer.data_free_method = cgltf_data_free_method_none;
      continue;
    }
    MOSAIC_TRY_ASSIGN(std::vector<u8> bytes, source.assets->ReadBytes(path));
    if (bytes.size() > kMaxExternalBufferBytes - external_bytes_total) {
      return Unsupported("external buffers exceed the byte budget");
    }
    external_bytes_total += bytes.size();
    if (bytes.size() < buffer.size) {
      return Malformed("external buffer is truncated: " + path);
    }
    const size_t slot = doc.external.size();
    doc.external.push_back(std::move(bytes));
    loaded_external.emplace(path, slot);
    buffer.data = doc.external[slot].data();
    buffer.data_free_method = cgltf_data_free_method_none;
  }
  if (cgltf_load_buffers(&options, &data, nullptr) != cgltf_result_success) {
    return Malformed("failed to load buffers");
  }
  return {};
}

[[nodiscard]] Result<Document> Parse(std::span<const u8> bytes, const UriSource &source) {
  if (bytes.size() > kMaxDocumentBytes) {
    return Unsupported("document is too large");
  }
  cgltf_options options{};
  cgltf_data *raw = nullptr;
  if (cgltf_parse(&options, bytes.data(), bytes.size(), &raw) != cgltf_result_success) {
    return Malformed("not a well-formed glTF 2.0 document");
  }
  Document doc;
  doc.data.reset(raw);

  for (size_t i = 0u; i < raw->extensions_required_count; ++i) {
    const std::string name = JsonString(raw->extensions_required[i]);
    if (!name.starts_with("KHR_materials_") && name != "KHR_texture_transform" &&
        name != "KHR_mesh_quantization" && name != "KHR_lights_punctual") {
      return Unsupported("required extension " + name);
    }
  }
  MOSAIC_TRY(LoadBuffers(doc, options, source));
  MOSAIC_TRY(CheckRanges(*raw));
  if (cgltf_validate(raw) != cgltf_result_success) {
    return Malformed("validation failed");
  }
  return doc;
}

[[nodiscard]] const u8 *ViewData(const cgltf_buffer_view &view) noexcept {
  return static_cast<const u8 *>(view.buffer->data) + view.offset;
}

template <typename T> [[nodiscard]] T Load(const u8 *bytes) noexcept {
  T value{};
  std::memcpy(&value, bytes, sizeof(T));
  return value;
}

[[nodiscard]] u32 LoadIndex(const u8 *bytes, cgltf_component_type type) noexcept {
  switch (type) {
  case cgltf_component_type_r_8u:
    return *bytes;
  case cgltf_component_type_r_16u:
    return Load<u16>(bytes);
  default:
    return Load<u32>(bytes);
  }
}

[[nodiscard]] f32 LoadFloat(const u8 *bytes, cgltf_component_type type, bool normalized) noexcept {
  switch (type) {
  case cgltf_component_type_r_32f:
    return Load<f32>(bytes);
  case cgltf_component_type_r_8: {
    const auto v = static_cast<f32>(Load<i8>(bytes));
    return normalized ? std::max(v / 127.0f, -1.0f) : v;
  }
  case cgltf_component_type_r_16: {
    const auto v = static_cast<f32>(Load<i16>(bytes));
    return normalized ? std::max(v / 32767.0f, -1.0f) : v;
  }
  case cgltf_component_type_r_8u:
    return static_cast<f32>(*bytes) / (normalized ? 255.0f : 1.0f);
  case cgltf_component_type_r_16u:
    return static_cast<f32>(Load<u16>(bytes)) / (normalized ? 65535.0f : 1.0f);
  default:
    return static_cast<f32>(Load<u32>(bytes));
  }
}

/* Random access to a range-checked accessor. Only sparse accessors are
   materialized, so shared vertex buffers cost what is actually referenced. */
class AccessorReader {
public:
  [[nodiscard]] static Result<AccessorReader> Open(const cgltf_accessor *accessor,
                                                   cgltf_type type) {
    /* cgltf matrix layouts below 4-byte components are padded; only tightly
       packed types are read. */
    if (accessor == nullptr || accessor->type != type ||
        (type == cgltf_type_mat4 && accessor->component_type != cgltf_component_type_r_32f)) {
      return Malformed("accessor has an unexpected type");
    }
    AccessorReader reader;
    reader.accessor_ = accessor;
    reader.components_ = cgltf_num_components(type);
    reader.component_size_ = cgltf_component_size(accessor->component_type);
    if (accessor->is_sparse) {
      const cgltf_accessor_sparse &sparse = accessor->sparse;
      const size_t element = reader.components_ * reader.component_size_;
      const size_t index_size = cgltf_component_size(sparse.indices_component_type);
      const u8 *indices = ViewData(*sparse.indices_buffer_view) + sparse.indices_byte_offset;
      const u8 *values = ViewData(*sparse.values_buffer_view) + sparse.values_byte_offset;
      for (size_t i = 0u; i < sparse.count; ++i) {
        const u32 index = LoadIndex(indices + i * index_size, sparse.indices_component_type);
        if (index >= accessor->count) {
          return Malformed("sparse index is out of range");
        }
        reader.overrides_[index] = values + i * element;
      }
    }
    return reader;
  }

  [[nodiscard]] size_t Count() const noexcept { return accessor_->count; }
  [[nodiscard]] bool IsUnsignedInteger() const noexcept {
    const auto type = accessor_->component_type;
    return !accessor_->normalized &&
           (type == cgltf_component_type_r_8u || type == cgltf_component_type_r_16u ||
            type == cgltf_component_type_r_32u);
  }

  /* `index` must be below Count(). Returns false for non-finite values. */
  [[nodiscard]] bool Floats(size_t index, f32 *out) const noexcept {
    const u8 *element = Element(index);
    bool finite = true;
    for (size_t c = 0u; c < components_; ++c) {
      out[c] = element == nullptr ? 0.0f
                                  : LoadFloat(element + c * component_size_,
                                              accessor_->component_type, accessor_->normalized);
      finite = finite && std::isfinite(out[c]);
    }
    return finite;
  }

  /* Requires IsUnsignedInteger() and index below Count(). */
  void Uints(size_t index, u32 *out) const noexcept {
    const u8 *element = Element(index);
    for (size_t c = 0u; c < components_; ++c) {
      out[c] = element == nullptr
                   ? 0u
                   : LoadIndex(element + c * component_size_, accessor_->component_type);
    }
  }

private:
  [[nodiscard]] const u8 *Element(size_t index) const noexcept {
    if (!overrides_.empty()) {
      if (const auto it = overrides_.find(static_cast<u32>(index)); it != overrides_.end()) {
        return it->second;
      }
    }
    if (accessor_->buffer_view == nullptr) {
      return nullptr;
    }
    return ViewData(*accessor_->buffer_view) + accessor_->offset + index * accessor_->stride;
  }

  const cgltf_accessor *accessor_ = nullptr;
  size_t components_ = 0u;
  size_t component_size_ = 0u;
  std::unordered_map<u32, const u8 *> overrides_;
};

[[nodiscard]] bool IsFinite(const glm::mat4 &m) noexcept {
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      if (!std::isfinite(m[c][r])) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] glm::quat NormalizedQuat(const f32 *xyzw) noexcept {
  const glm::quat raw(xyzw[3], xyzw[0], xyzw[1], xyzw[2]);
  const f32 len = glm::length(raw);
  if (len > 1e-7f && std::isfinite(len)) {
    return raw / len;
  }
  return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

[[nodiscard]] glm::mat4 ComposeTrs(const glm::vec3 &t, const glm::quat &r, const glm::vec3 &s) {
  return glm::translate(glm::mat4(1.0f), t) * glm::mat4_cast(r) * glm::scale(glm::mat4(1.0f), s);
}

[[nodiscard]] glm::mat4 LocalMatrix(const cgltf_node &node) {
  if (node.has_matrix) {
    const glm::mat4 m = glm::make_mat4(node.matrix);
    return IsFinite(m) ? m : glm::mat4(1.0f);
  }
  const glm::vec3 t = (std::isfinite(node.translation[0]) && std::isfinite(node.translation[1]) &&
                       std::isfinite(node.translation[2]))
                          ? glm::make_vec3(node.translation)
                          : glm::vec3(0.0f);
  const glm::vec3 s =
      (std::isfinite(node.scale[0]) && std::isfinite(node.scale[1]) && std::isfinite(node.scale[2]))
          ? glm::make_vec3(node.scale)
          : glm::vec3(1.0f);
  const glm::mat4 out = ComposeTrs(t, NormalizedQuat(node.rotation), s);
  return IsFinite(out) ? out : glm::mat4(1.0f);
}

/* Bind poses are pure TRS: shear in an authored matrix is dropped. */
[[nodiscard]] glm::mat4 BindPose(const cgltf_node &node) {
  const glm::mat4 m = LocalMatrix(node);
  if (!node.has_matrix) {
    return m;
  }
  glm::mat3 basis(m);
  glm::vec3 scale(glm::length(basis[0]), glm::length(basis[1]), glm::length(basis[2]));
  if (glm::determinant(basis) < 0.0f) {
    scale = -scale;
  }
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(scale[c]) || std::abs(scale[c]) < 1e-12f) {
      return m;
    }
    basis[c] /= scale[c];
  }
  const glm::mat4 out = ComposeTrs(glm::vec3(m[3]), glm::normalize(glm::quat_cast(basis)), scale);
  return IsFinite(out) ? out : m;
}

[[nodiscard]] std::string NodeName(const cgltf_data &data, const cgltf_node &node) {
  std::string name = JsonString(node.name);
  if (name.empty()) {
    name = "nodes[" + std::to_string(&node - data.nodes) + "]";
  }
  return name;
}

/* The default scene as a tree. More than one root is grouped under a synthetic
   identity node named "ROOT", as the source importer does. */
struct SceneTree {
  std::vector<const cgltf_node *> roots;
  std::vector<const cgltf_node *> preorder;
  std::vector<glm::mat4> world; /* parallel to data.nodes */
  std::vector<u8> visited;      /* parallel to data.nodes */
};

[[nodiscard]] Result<SceneTree> WalkScene(const cgltf_data &data) {
  SceneTree tree;
  const cgltf_scene *scene =
      data.scene != nullptr ? data.scene : (data.scenes_count > 0u ? data.scenes : nullptr);
  if (scene != nullptr) {
    tree.roots.assign(scene->nodes, scene->nodes + scene->nodes_count);
  } else {
    for (size_t i = 0u; i < data.nodes_count; ++i) {
      if (data.nodes[i].parent == nullptr) {
        tree.roots.push_back(&data.nodes[i]);
      }
    }
  }
  tree.world.assign(data.nodes_count, glm::mat4(1.0f));
  tree.visited.assign(data.nodes_count, 0u);

  std::vector<const cgltf_node *> stack(tree.roots.rbegin(), tree.roots.rend());
  while (!stack.empty()) {
    const cgltf_node *node = stack.back();
    stack.pop_back();
    const size_t index = static_cast<size_t>(node - data.nodes);
    if (tree.visited[index] != 0u) {
      return Malformed("node hierarchy is not a tree");
    }
    tree.visited[index] = 1u;
    const glm::mat4 local = LocalMatrix(*node);
    tree.world[index] = node->parent != nullptr
                            ? tree.world[static_cast<size_t>(node->parent - data.nodes)] * local
                            : local;
    if (!IsFinite(tree.world[index])) {
      return Malformed("node transform is not finite");
    }
    tree.preorder.push_back(node);
    for (size_t c = node->children_count; c > 0u; --c) {
      stack.push_back(node->children[c - 1u]);
    }
  }
  return tree;
}

struct Vertex {
  glm::vec3 position{0.0f};
  glm::vec3 normal{0.0f};
  glm::vec2 uv{0.0f};
  glm::vec3 tangent{0.0f};
  f32 handedness = 1.0f;
};

/* One triangle-list primitive in mesh space, holding only referenced vertices. */
struct Primitive {
  std::vector<Vertex> vertices;
  std::vector<u32> source_vertices; /* accessor index of each vertex */
  std::vector<u32> indices;
  bool has_uv = false;
  bool has_tangents = false;
};

[[nodiscard]] const cgltf_accessor *FindAttribute(const cgltf_primitive &prim,
                                                  cgltf_attribute_type type, int set = 0) {
  for (size_t i = 0u; i < prim.attributes_count; ++i) {
    if (prim.attributes[i].type == type && prim.attributes[i].index == set) {
      return prim.attributes[i].data;
    }
  }
  return nullptr;
}

using PositionKey = std::array<f32, 3>;

[[nodiscard]] PositionKey KeyOf(const glm::vec3 &v) noexcept { return {v.x, v.y, v.z}; }

[[nodiscard]] glm::vec3 SafeNormalize(const glm::vec3 &v) noexcept {
  const f32 len = glm::length(v);
  return (len > 1e-12f && std::isfinite(len)) ? v / len : glm::vec3(0.0f);
}

/* Smooth normals shared by all vertices at one position. */
void GenerateNormals(Primitive &prim) {
  std::map<PositionKey, glm::vec3> sums;
  for (size_t f = 0u; f + 2u < prim.indices.size(); f += 3u) {
    const glm::vec3 &p0 = prim.vertices[prim.indices[f]].position;
    const glm::vec3 face =
        SafeNormalize(glm::cross(prim.vertices[prim.indices[f + 1u]].position - p0,
                                 prim.vertices[prim.indices[f + 2u]].position - p0));
    for (size_t c = 0u; c < 3u; ++c) {
      sums[KeyOf(prim.vertices[prim.indices[f + c]].position)] += face;
    }
  }
  for (Vertex &v : prim.vertices) {
    v.normal = SafeNormalize(sums[KeyOf(v.position)]);
  }
}

/* The bitangent points along -dP/dv of the top-left-origin UVs, which is the
   glTF tangent convention and what the source importer generates. */
void GenerateTangents(Primitive &prim) {
  std::vector<glm::vec3> tangents(prim.vertices.size(), glm::vec3(0.0f));
  std::vector<glm::vec3> bitangents(prim.vertices.size(), glm::vec3(0.0f));
  for (size_t f = 0u; f + 2u < prim.indices.size(); f += 3u) {
    const Vertex &v0 = prim.vertices[prim.indices[f]];
    const Vertex &v1 = prim.vertices[prim.indices[f + 1u]];
    const Vertex &v2 = prim.vertices[prim.indices[f + 2u]];
    const glm::vec3 v = v1.position - v0.position;
    const glm::vec3 w = v2.position - v0.position;
    glm::vec2 s = v1.uv - v0.uv;
    glm::vec2 t = v2.uv - v0.uv;
    const f32 direction = (t.x * s.y - t.y * s.x) < 0.0f ? -1.0f : 1.0f;
    if (s.x * t.y == s.y * t.x) {
      s = {0.0f, 1.0f};
      t = {1.0f, 0.0f};
    }
    const glm::vec3 tangent = (w * s.y - v * t.y) * direction;
    const glm::vec3 bitangent = (w * s.x - v * t.x) * direction;
    for (size_t c = 0u; c < 3u; ++c) {
      const u32 index = prim.indices[f + c];
      const glm::vec3 &n = prim.vertices[index].normal;
      tangents[index] += SafeNormalize(tangent - n * glm::dot(tangent, n));
      bitangents[index] += SafeNormalize(bitangent - n * glm::dot(bitangent, n));
    }
  }

  /* Weld across split vertices that share position, normal and handedness. */
  using Key = std::array<f32, 7>;
  const auto key_of = [&](size_t i) {
    const Vertex &v = prim.vertices[i];
    const f32 side =
        glm::dot(glm::cross(v.normal, tangents[i]), bitangents[i]) < 0.0f ? -1.0f : 1.0f;
    return Key{v.position.x, v.position.y, v.position.z, v.normal.x, v.normal.y, v.normal.z, side};
  };
  std::map<Key, glm::vec3> welded;
  for (size_t i = 0u; i < prim.vertices.size(); ++i) {
    welded[key_of(i)] += SafeNormalize(tangents[i]);
  }
  for (size_t i = 0u; i < prim.vertices.size(); ++i) {
    const Key key = key_of(i);
    prim.vertices[i].tangent = SafeNormalize(welded[key]);
    prim.vertices[i].handedness = key[6];
  }
}

struct Budget {
  size_t vertices = 0u;
  size_t indices = 0u;
  size_t keyframes = 0u;
  u64 pixels = 0u;

  [[nodiscard]] static bool Take(size_t &used, size_t amount, size_t limit) noexcept {
    if (amount > limit - used) {
      return false;
    }
    used += amount;
    return true;
  }
};

[[nodiscard]] bool IsTriangles(const cgltf_primitive &prim) noexcept {
  return prim.type == cgltf_primitive_type_triangles ||
         prim.type == cgltf_primitive_type_triangle_strip ||
         prim.type == cgltf_primitive_type_triangle_fan;
}

[[nodiscard]] Result<Primitive> ReadPrimitive(const cgltf_primitive &source, Budget &budget) {
  Primitive out;
  if (source.has_draco_mesh_compression) {
    return Unsupported("Draco compression is not supported");
  }
  const cgltf_accessor *position_accessor = FindAttribute(source, cgltf_attribute_type_position);
  if (!IsTriangles(source) || position_accessor == nullptr) {
    return out;
  }
  MOSAIC_TRY_ASSIGN(const AccessorReader positions,
                    AccessorReader::Open(position_accessor, cgltf_type_vec3));
  const size_t source_count = positions.Count();

  std::vector<u32> raw;
  if (source.indices != nullptr) {
    MOSAIC_TRY_ASSIGN(const AccessorReader indices,
                      AccessorReader::Open(source.indices, cgltf_type_scalar));
    if (!indices.IsUnsignedInteger()) {
      return Malformed("index accessor is not an unsigned integer");
    }
    if (indices.Count() > kMaxIndices - budget.indices) {
      return Unsupported("mesh has too many indices");
    }
    raw.resize(indices.Count());
    for (size_t i = 0u; i < raw.size(); ++i) {
      indices.Uints(i, &raw[i]);
      if (raw[i] >= source_count) {
        return Malformed("vertex index is out of range");
      }
    }
  } else {
    if (source_count > kMaxVertices - budget.vertices) {
      return Unsupported("mesh has too many vertices");
    }
    raw.resize(source_count);
    for (size_t i = 0u; i < raw.size(); ++i) {
      raw[i] = static_cast<u32>(i);
    }
  }

  /* Vertices are emitted in order of first use. */
  std::unordered_map<u32, u32> remap;
  std::vector<u32> local(raw.size());
  for (size_t i = 0u; i < raw.size(); ++i) {
    const auto [it, inserted] =
        remap.try_emplace(raw[i], static_cast<u32>(out.source_vertices.size()));
    if (inserted) {
      out.source_vertices.push_back(raw[i]);
    }
    local[i] = it->second;
  }

  if (source.type == cgltf_primitive_type_triangles) {
    local.resize(local.size() / 3u * 3u);
    out.indices = std::move(local);
  } else if (local.size() >= 3u) {
    if (local.size() > kMaxIndices / 3u) {
      return Unsupported("mesh has too many indices");
    }
    const bool fan = source.type == cgltf_primitive_type_triangle_fan;
    out.indices.reserve((local.size() - 2u) * 3u);
    for (size_t i = 0u; i + 2u < local.size(); ++i) {
      if (fan) {
        out.indices.insert(out.indices.end(), {local[0], local[i + 1u], local[i + 2u]});
      } else if (i % 2u != 0u) {
        out.indices.insert(out.indices.end(), {local[i + 1u], local[i], local[i + 2u]});
      } else {
        out.indices.insert(out.indices.end(), {local[i], local[i + 1u], local[i + 2u]});
      }
    }
  }
  if (out.indices.empty()) {
    return Primitive{};
  }
  if (!Budget::Take(budget.vertices, out.source_vertices.size(), kMaxVertices) ||
      !Budget::Take(budget.indices, out.indices.size(), kMaxIndices)) {
    return Unsupported("mesh has too many vertices or indices");
  }

  out.vertices.resize(out.source_vertices.size());
  const auto read_stream = [&](const cgltf_accessor *accessor, cgltf_type type,
                               auto &&assign) -> VoidResult {
    MOSAIC_TRY_ASSIGN(const AccessorReader reader, AccessorReader::Open(accessor, type));
    if (reader.Count() != source_count) {
      return Malformed("vertex attribute counts differ");
    }
    for (size_t i = 0u; i < out.vertices.size(); ++i) {
      f32 values[4]{};
      if (!reader.Floats(out.source_vertices[i], values)) {
        return Malformed("vertex attribute is not finite");
      }
      assign(out.vertices[i], values);
    }
    return {};
  };

  MOSAIC_TRY(read_stream(position_accessor, cgltf_type_vec3,
                         [](Vertex &v, const f32 *f) { v.position = {f[0], f[1], f[2]}; }));
  const cgltf_accessor *uvs = FindAttribute(source, cgltf_attribute_type_texcoord);
  if (uvs != nullptr) {
    out.has_uv = true;
    MOSAIC_TRY(
        read_stream(uvs, cgltf_type_vec2, [](Vertex &v, const f32 *f) { v.uv = {f[0], f[1]}; }));
  }
  const cgltf_accessor *normals = FindAttribute(source, cgltf_attribute_type_normal);
  if (normals != nullptr) {
    MOSAIC_TRY(read_stream(normals, cgltf_type_vec3, [](Vertex &v, const f32 *f) {
      v.normal = SafeNormalize({f[0], f[1], f[2]});
    }));
  } else {
    GenerateNormals(out);
  }
  /* Authored tangents are only meaningful together with authored normals. */
  const cgltf_accessor *tangents = FindAttribute(source, cgltf_attribute_type_tangent);
  if (tangents != nullptr && normals != nullptr) {
    out.has_tangents = true;
    MOSAIC_TRY(read_stream(tangents, cgltf_type_vec4, [](Vertex &v, const f32 *f) {
      v.tangent = {f[0], f[1], f[2]};
      v.handedness = f[3] < 0.0f ? -1.0f : 1.0f;
    }));
  } else if (out.has_uv) {
    out.has_tangents = true;
    GenerateTangents(out);
  }
  return out;
}

/* Appends one instance. `world` is baked into rigid meshes; skinned documents
   pass identity and stay in bind-pose space. */
void AppendInstance(const Primitive &prim, const glm::mat4 &world, std::string name,
                    u32 material_index, LoadedMesh &mesh) {
  const u32 base_vertex = static_cast<u32>(mesh.vertices.size());
  const u32 first_index = static_cast<u32>(mesh.indices.size());
  const glm::mat3 linear(world);
  const f32 det = glm::determinant(linear);
  const bool flip = det < 0.0f;
  const glm::mat3 normal_matrix =
      std::abs(det) > 1e-8f ? glm::transpose(glm::inverse(linear)) : glm::mat3(1.0f);

  for (const Vertex &source : prim.vertices) {
    MeshVertex v;
    const glm::vec3 p = glm::vec3(world * glm::vec4(source.position, 1.0f));
    glm::vec3 n = SafeNormalize(normal_matrix * source.normal);
    if (n == glm::vec3(0.0f)) {
      n = {0.0f, 1.0f, 0.0f};
    }
    v.px = p.x;
    v.py = p.y;
    v.pz = p.z;
    v.nx = n.x;
    v.ny = n.y;
    v.nz = n.z;
    v.u = source.uv.x;
    v.v = source.uv.y;
    if (prim.has_tangents) {
      const glm::vec3 t = SafeNormalize(linear * source.tangent);
      v.tx = t.x;
      v.ty = t.y;
      v.tz = t.z;
      v.tw = flip ? -source.handedness : source.handedness;
    }
    mesh.vertices.push_back(v);
  }
  for (size_t f = 0u; f + 2u < prim.indices.size(); f += 3u) {
    mesh.indices.push_back(base_vertex + prim.indices[f]);
    mesh.indices.push_back(base_vertex + prim.indices[f + (flip ? 2u : 1u)]);
    mesh.indices.push_back(base_vertex + prim.indices[f + (flip ? 1u : 2u)]);
  }
  mesh.submeshes.push_back(SubMesh{.name = std::move(name),
                                   .first_index = first_index,
                                   .index_count = static_cast<u32>(prim.indices.size()),
                                   .material_index = material_index});
}

[[nodiscard]] VoidResult AppendSkinWeights(const cgltf_primitive &source, const Primitive &prim,
                                           const std::vector<u16> &skin_to_joint,
                                           LoadedMesh &mesh) {
  std::vector<VertexInfluences> influences(prim.vertices.size());
  for (int set = 0; set < static_cast<int>(source.attributes_count); ++set) {
    const cgltf_accessor *joints_accessor = FindAttribute(source, cgltf_attribute_type_joints, set);
    const cgltf_accessor *weights_accessor =
        FindAttribute(source, cgltf_attribute_type_weights, set);
    if (joints_accessor == nullptr || weights_accessor == nullptr) {
      break;
    }
    MOSAIC_TRY_ASSIGN(const AccessorReader joints,
                      AccessorReader::Open(joints_accessor, cgltf_type_vec4));
    MOSAIC_TRY_ASSIGN(const AccessorReader weights,
                      AccessorReader::Open(weights_accessor, cgltf_type_vec4));
    if (!joints.IsUnsignedInteger() || joints.Count() != weights.Count()) {
      return Malformed("invalid skinning attributes");
    }
    for (size_t i = 0u; i < influences.size(); ++i) {
      const u32 index = prim.source_vertices[i];
      u32 joint[4]{};
      f32 weight[4]{};
      if (index >= joints.Count() || !weights.Floats(index, weight)) {
        return Malformed("invalid skinning attributes");
      }
      joints.Uints(index, joint);
      for (size_t c = 0u; c < 4u; ++c) {
        if (weight[c] <= 0.0f) {
          continue;
        }
        if (joint[c] >= skin_to_joint.size()) {
          return Malformed("vertex references a joint outside its skin");
        }
        influences[i].Add(skin_to_joint[joint[c]], weight[c]);
      }
    }
  }
  for (VertexInfluences &influence : influences) {
    mesh.skin_weights.push_back(influence.Quantize());
  }
  return {};
}

struct Skeleton {
  SkeletonAsset asset;
  std::unordered_map<const cgltf_node *, u32> joint_of_node;

  void Add(std::string name, i32 parent, const glm::mat4 &inverse_bind, const glm::mat4 &bind) {
    asset.joint_names.push_back(std::move(name));
    asset.parent_indices.push_back(parent);
    asset.inverse_bind_matrices.push_back(inverse_bind);
    asset.local_bind_poses.push_back(bind);
  }
};

/* Joints are every skin joint plus its ancestors, parent before child. */
[[nodiscard]] Result<Skeleton> BuildSkeleton(const cgltf_data &data, const SceneTree &tree,
                                             const std::vector<const cgltf_skin *> &skins) {
  std::vector<const cgltf_node *> bones;
  std::unordered_map<const cgltf_node *, glm::mat4> offsets;
  for (const cgltf_skin *skin : skins) {
    if (skin == nullptr) {
      continue;
    }
    std::optional<AccessorReader> matrices;
    if (skin->inverse_bind_matrices != nullptr) {
      MOSAIC_TRY_ASSIGN(AccessorReader reader,
                        AccessorReader::Open(skin->inverse_bind_matrices, cgltf_type_mat4));
      if (reader.Count() < skin->joints_count) {
        return Malformed("skin has too few inverse bind matrices");
      }
      matrices = std::move(reader);
    }
    for (size_t j = 0u; j < skin->joints_count; ++j) {
      const cgltf_node *node = skin->joints[j];
      glm::mat4 offset(1.0f);
      if (matrices && !matrices->Floats(j, glm::value_ptr(offset))) {
        return Malformed("inverse bind matrix is not finite");
      }
      if (offsets.try_emplace(node, offset).second) {
        bones.push_back(node);
      }
    }
  }

  std::vector<u8> needed(data.nodes_count, 0u);
  bool any_in_tree = false;
  for (const cgltf_node *bone : bones) {
    if (tree.visited[static_cast<size_t>(bone - data.nodes)] == 0u) {
      continue;
    }
    any_in_tree = true;
    for (const cgltf_node *node = bone; node != nullptr; node = node->parent) {
      u8 &mark = needed[static_cast<size_t>(node - data.nodes)];
      if (mark != 0u) {
        break;
      }
      mark = 1u;
    }
  }

  Skeleton out;
  const bool synthetic_root = tree.roots.size() != 1u;
  if (synthetic_root && any_in_tree) {
    out.Add("ROOT", -1, glm::mat4(1.0f), glm::mat4(1.0f));
  }
  const auto offset_of = [&](const cgltf_node *node) {
    const auto it = offsets.find(node);
    return it != offsets.end() ? it->second : glm::mat4(1.0f);
  };
  for (const cgltf_node *node : tree.preorder) {
    if (needed[static_cast<size_t>(node - data.nodes)] == 0u) {
      continue;
    }
    i32 parent = synthetic_root ? 0 : -1;
    if (node->parent != nullptr) {
      parent = static_cast<i32>(out.joint_of_node.at(node->parent));
    }
    out.joint_of_node.emplace(node, out.asset.JointCount());
    out.Add(NodeName(data, *node), parent, offset_of(node), BindPose(*node));
  }
  for (const cgltf_node *bone : bones) {
    if (!out.joint_of_node.contains(bone)) {
      out.joint_of_node.emplace(bone, out.asset.JointCount());
      out.Add(NodeName(data, *bone), -1, offset_of(bone), glm::mat4(1.0f));
    }
  }
  if (out.asset.JointCount() > kMaxJoints) {
    return Unsupported("skeleton has too many joints");
  }
  if (!synthetic_root) {
    const glm::mat4 root = LocalMatrix(*tree.roots.front());
    const f32 det = glm::determinant(root);
    if (std::abs(det) > 1e-8f && std::isfinite(det)) {
      out.asset.global_inverse = glm::inverse(root);
    }
  }
  return out;
}

using JointOfNode = std::function<std::optional<u32>(const cgltf_node &)>;

[[nodiscard]] Result<AnimationClip> ReadClip(const cgltf_animation &animation,
                                             const JointOfNode &joint_of, Budget &budget) {
  AnimationClip clip;
  clip.name = JsonString(animation.name);
  std::unordered_map<const cgltf_node *, size_t> track_of_node;
  /* Node of each track, and which of translation/rotation/scale it animates. */
  std::vector<std::pair<const cgltf_node *, u32>> tracked;

  for (size_t c = 0u; c < animation.channels_count; ++c) {
    const cgltf_animation_channel &channel = animation.channels[c];
    if (channel.sampler == nullptr) {
      return Malformed("animation channel has no sampler");
    }
    MOSAIC_TRY_ASSIGN(const AccessorReader input,
                      AccessorReader::Open(channel.sampler->input, cgltf_type_scalar));
    if (!Budget::Take(budget.keyframes, input.Count(), kMaxKeyframes)) {
      return Unsupported("animation has too many keyframes");
    }
    std::vector<f32> times(input.Count());
    for (size_t i = 0u; i < times.size(); ++i) {
      if (!input.Floats(i, &times[i]) || (i > 0u && times[i] < times[i - 1u])) {
        return Malformed("animation times must be finite and ascending");
      }
    }
    clip.duration = std::max(clip.duration, times.back());

    const cgltf_node *node = channel.target_node;
    const auto path = channel.target_path;
    const bool is_rotation = path == cgltf_animation_path_type_rotation;
    if (node == nullptr || (path != cgltf_animation_path_type_translation && !is_rotation &&
                            path != cgltf_animation_path_type_scale)) {
      continue;
    }
    const std::optional<u32> joint = joint_of(*node);
    if (!joint) {
      continue;
    }
    const auto [it, inserted] = track_of_node.try_emplace(node, clip.tracks.size());
    if (inserted) {
      clip.tracks.push_back(JointTrack{.joint_index = *joint});
      tracked.emplace_back(node, 0u);
    }
    JointTrack &track = clip.tracks[it->second];
    const u32 bit = path == cgltf_animation_path_type_translation ? 1u : (is_rotation ? 2u : 4u);
    if ((tracked[it->second].second & bit) != 0u) {
      return Malformed("animation targets one node property twice");
    }
    tracked[it->second].second |= bit;

    MOSAIC_TRY_ASSIGN(const AccessorReader output,
                      AccessorReader::Open(channel.sampler->output,
                                           is_rotation ? cgltf_type_vec4 : cgltf_type_vec3));
    /* Cubic spline keys are (in-tangent, value, out-tangent). Clips carry no
       tangents, so only the values are kept and interpolated linearly. */
    const bool cubic = channel.sampler->interpolation == cgltf_interpolation_type_cubic_spline;
    const size_t stride = cubic ? 3u : 1u;
    if (output.Count() / stride != times.size() || output.Count() % stride != 0u) {
      return Malformed("animation key and value counts differ");
    }
    for (size_t i = 0u; i < times.size(); ++i) {
      f32 v[4]{};
      if (!output.Floats(i * stride + (cubic ? 1u : 0u), v)) {
        return Malformed("animation value is not finite");
      }
      if (bit == 1u) {
        track.positions.emplace_back(v[0], v[1], v[2]);
      } else if (bit == 2u) {
        track.rotations.push_back(NormalizedQuat(v));
      } else {
        track.scales.emplace_back(v[0], v[1], v[2]);
      }
    }
    (bit == 1u ? track.pos_times : (bit == 2u ? track.rot_times : track.scl_times)) =
        std::move(times);
  }

  /* A property without a channel holds the node's authored value. */
  for (size_t i = 0u; i < clip.tracks.size(); ++i) {
    JointTrack &track = clip.tracks[i];
    const auto [node, animated] = tracked[i];
    if ((animated & 1u) == 0u && node->has_translation) {
      if (!std::isfinite(node->translation[0]) || !std::isfinite(node->translation[1]) ||
          !std::isfinite(node->translation[2])) {
        return Malformed("node translation is not finite");
      }
      track.pos_times = {0.0f};
      track.positions = {glm::make_vec3(node->translation)};
    }
    if ((animated & 2u) == 0u && node->has_rotation) {
      track.rot_times = {0.0f};
      track.rotations = {NormalizedQuat(node->rotation)};
    }
    if ((animated & 4u) == 0u && node->has_scale) {
      if (!std::isfinite(node->scale[0]) || !std::isfinite(node->scale[1]) ||
          !std::isfinite(node->scale[2])) {
        return Malformed("node scale is not finite");
      }
      track.scl_times = {0.0f};
      track.scales = {glm::make_vec3(node->scale)};
    }
  }
  return clip;
}

/* Decodes each referenced image once and hands copies to materials. */
class ImageSource {
public:
  struct Slot {
    std::string path;
    std::optional<DecodedImage> image;
  };

  ImageSource(const cgltf_data &data, const UriSource &source) : data_(data), source_(source) {
    u32 embedded = 0u;
    slots_.resize(data.images_count);
    decoded_.assign(data.images_count, 0u);
    for (size_t i = 0u; i < data.images_count; ++i) {
      const cgltf_image &image = data.images[i];
      if (image.buffer_view != nullptr || (image.uri != nullptr && IsDataUri(image.uri))) {
        slots_[i].path = "*" + std::to_string(embedded++);
      } else {
        slots_[i].path = JsonString(image.uri);
      }
    }
  }

  [[nodiscard]] VoidResult Assign(const cgltf_texture *texture, std::string &path,
                                  std::optional<DecodedImage> &image, Budget &budget) {
    if (texture == nullptr || texture->image == nullptr) {
      return {};
    }
    const size_t index = static_cast<size_t>(texture->image - data_.images);
    if (decoded_[index] == 0u) {
      MOSAIC_TRY(Decode(data_.images[index], slots_[index]));
      decoded_[index] = 1u;
    }
    path = slots_[index].path;
    if (const std::optional<DecodedImage> &source = slots_[index].image; source) {
      const u64 pixels = u64{source->width} * source->height;
      if (pixels > kMaxTotalPixels - budget.pixels) {
        return Unsupported("textures exceed the decoded pixel budget");
      }
      budget.pixels += pixels;
      image = *source;
    }
    return {};
  }

private:
  /* Undecodable or missing images leave `slot.image` empty; unsafe URIs fail. */
  [[nodiscard]] VoidResult Decode(const cgltf_image &image, Slot &slot) {
    std::vector<u8> owned;
    std::span<const u8> encoded;
    if (image.buffer_view != nullptr) {
      encoded = {ViewData(*image.buffer_view), image.buffer_view->size};
    } else if (image.uri != nullptr && IsDataUri(image.uri)) {
      const std::string uri = JsonString(image.uri);
      MOSAIC_TRY_ASSIGN(const auto payload, Base64Payload(uri.c_str()));
      cgltf_options options{};
      void *bytes = nullptr;
      if (cgltf_load_buffer_base64(&options, payload.second, payload.first, &bytes) !=
          cgltf_result_success) {
        return Malformed("invalid base64 image data");
      }
      const auto *first = static_cast<const u8 *>(bytes);
      owned.assign(first, first + payload.second);
      std::free(bytes);
      encoded = owned;
    } else if (!slot.path.empty()) {
      MOSAIC_TRY_ASSIGN(const std::string path, ResolveUri(slot.path, source_));
      if (source_.assets == nullptr) {
        return {};
      }
      MOSAIC_TRY_ASSIGN(const bool exists, source_.assets->Exists(path));
      if (!exists) {
        return {};
      }
      MOSAIC_TRY_ASSIGN(owned, source_.assets->ReadBytes(path));
      encoded = owned;
    }
    if (!encoded.empty()) {
      if (auto decoded = DecodeImageFromMemory(encoded, false); decoded) {
        slot.image = std::move(*decoded);
      }
    }
    return {};
  }

  const cgltf_data &data_;
  const UriSource &source_;
  std::vector<Slot> slots_;
  std::vector<u8> decoded_;
};

/* One entry per glTF material plus a trailing default for primitives without
   one. */
[[nodiscard]] VoidResult ReadMaterials(const cgltf_data &data, const UriSource &source,
                                       Budget &budget, LoadedMesh &mesh) {
  ImageSource images(data, source);
  mesh.materials.reserve(data.materials_count + 1u);
  for (size_t i = 0u; i <= data.materials_count; ++i) {
    ImportedMaterial out;
    out.metallic_factor = 1.0f;
    out.roughness_factor = 1.0f;
    if (i == data.materials_count) {
      mesh.materials.push_back(std::move(out));
      break;
    }
    const cgltf_material &material = data.materials[i];
    out.name = JsonString(material.name);
    const cgltf_texture *albedo = nullptr;
    const cgltf_texture *orm = nullptr;
    if (material.has_pbr_metallic_roughness) {
      const cgltf_pbr_metallic_roughness &pbr = material.pbr_metallic_roughness;
      for (size_t c = 0u; c < 4u; ++c) {
        if (std::isfinite(pbr.base_color_factor[c])) {
          out.base_color_factor[c] = pbr.base_color_factor[c];
        }
      }
      if (std::isfinite(pbr.metallic_factor)) {
        out.metallic_factor = std::clamp(pbr.metallic_factor, 0.0f, 1.0f);
      }
      if (std::isfinite(pbr.roughness_factor)) {
        out.roughness_factor = std::clamp(pbr.roughness_factor, 0.04f, 1.0f);
      }
      albedo = pbr.base_color_texture.texture;
      orm = pbr.metallic_roughness_texture.texture;
    }
    if (albedo == nullptr && material.has_pbr_specular_glossiness) {
      albedo = material.pbr_specular_glossiness.diffuse_texture.texture;
    }
    for (size_t c = 0u; c < 3u; ++c) {
      if (std::isfinite(material.emissive_factor[c])) {
        out.emissive_factor[c] = material.emissive_factor[c];
      }
    }
    MOSAIC_TRY(images.Assign(albedo, out.albedo_texture_path, out.albedo_image, budget));
    MOSAIC_TRY(images.Assign(material.normal_texture.texture, out.normal_texture_path,
                             out.normal_image, budget));
    MOSAIC_TRY(images.Assign(orm, out.orm_texture_path, out.orm_image, budget));
    mesh.materials.push_back(std::move(out));
  }
  return {};
}

[[nodiscard]] std::string PrimitiveName(const cgltf_data &data, const cgltf_mesh &mesh,
                                        size_t primitive) {
  std::string name = JsonString(mesh.name);
  if (name.empty()) {
    name = "meshes[" + std::to_string(&mesh - data.meshes) + "]";
  }
  if (mesh.primitives_count > 1u) {
    name += "-" + std::to_string(primitive);
  }
  return name;
}

[[nodiscard]] u32 MaterialIndex(const cgltf_data &data, const cgltf_primitive &prim) noexcept {
  return static_cast<u32>(prim.material != nullptr
                              ? static_cast<size_t>(prim.material - data.materials)
                              : data.materials_count);
}

} /* namespace */

Result<LoadedMesh> LoadGltfMesh(std::span<const u8> bytes, const UriSource &source) {
  MOSAIC_TRY_ASSIGN(const Document doc, Parse(bytes, source));
  const cgltf_data &data = *doc.data;
  MOSAIC_TRY_ASSIGN(const SceneTree tree, WalkScene(data));

  std::vector<const cgltf_skin *> mesh_skin(data.meshes_count, nullptr);
  bool skinned = false;
  for (const cgltf_node *node : tree.preorder) {
    if (node->mesh != nullptr && node->skin != nullptr && node->skin->joints_count > 0u) {
      mesh_skin[static_cast<size_t>(node->mesh - data.meshes)] = node->skin;
      skinned = true;
    }
  }

  LoadedMesh mesh;
  Budget budget;
  if (!skinned) {
    for (const cgltf_node *node : tree.preorder) {
      if (node->mesh == nullptr) {
        continue;
      }
      for (size_t p = 0u; p < node->mesh->primitives_count; ++p) {
        const cgltf_primitive &source_prim = node->mesh->primitives[p];
        MOSAIC_TRY_ASSIGN(const Primitive prim, ReadPrimitive(source_prim, budget));
        if (!prim.indices.empty()) {
          AppendInstance(prim, tree.world[static_cast<size_t>(node - data.nodes)],
                         NodeName(data, *node), MaterialIndex(data, source_prim), mesh);
        }
      }
    }
  } else {
    MOSAIC_TRY_ASSIGN(Skeleton skeleton, BuildSkeleton(data, tree, mesh_skin));
    for (size_t m = 0u; m < data.meshes_count; ++m) {
      std::vector<u16> skin_to_joint;
      if (const cgltf_skin *skin = mesh_skin[m]; skin != nullptr) {
        skin_to_joint.reserve(skin->joints_count);
        for (size_t j = 0u; j < skin->joints_count; ++j) {
          skin_to_joint.push_back(static_cast<u16>(skeleton.joint_of_node.at(skin->joints[j])));
        }
      }
      for (size_t p = 0u; p < data.meshes[m].primitives_count; ++p) {
        const cgltf_primitive &source_prim = data.meshes[m].primitives[p];
        MOSAIC_TRY_ASSIGN(const Primitive prim, ReadPrimitive(source_prim, budget));
        if (prim.indices.empty()) {
          continue;
        }
        AppendInstance(prim, glm::mat4(1.0f), PrimitiveName(data, data.meshes[m], p),
                       MaterialIndex(data, source_prim), mesh);
        if (skin_to_joint.empty()) {
          mesh.skin_weights.resize(mesh.vertices.size());
        } else {
          MOSAIC_TRY(AppendSkinWeights(source_prim, prim, skin_to_joint, mesh));
        }
      }
    }
    const JointOfNode joint_of = [&](const cgltf_node &node) -> std::optional<u32> {
      const auto it = skeleton.joint_of_node.find(&node);
      return it != skeleton.joint_of_node.end() ? std::optional<u32>(it->second) : std::nullopt;
    };
    mesh.clips.reserve(data.animations_count);
    for (size_t a = 0u; a < data.animations_count; ++a) {
      MOSAIC_TRY_ASSIGN(AnimationClip clip, ReadClip(data.animations[a], joint_of, budget));
      mesh.clips.push_back(std::move(clip));
    }
    (void)skeleton.asset.EnsureBindTrsCache();
    mesh.skeleton = std::move(skeleton.asset);
  }

  if (mesh.vertices.empty() || mesh.indices.empty()) {
    return Malformed("document contains no triangle geometry");
  }
  MOSAIC_TRY(ReadMaterials(data, source, budget, mesh));
  return mesh;
}

Result<std::vector<AnimationClip>> LoadGltfClips(std::span<const u8> bytes,
                                                 const SkeletonAsset &target_skeleton,
                                                 const UriSource &source) {
  MOSAIC_TRY_ASSIGN(const Document doc, Parse(bytes, source));
  const cgltf_data &data = *doc.data;
  const JointNameMap joints(target_skeleton);
  const JointOfNode joint_of = [&](const cgltf_node &node) -> std::optional<u32> {
    const u32 *joint = joints.Find(NodeName(data, node));
    return joint != nullptr ? std::optional<u32>(*joint) : std::nullopt;
  };

  std::vector<AnimationClip> clips;
  Budget budget;
  for (size_t a = 0u; a < data.animations_count; ++a) {
    MOSAIC_TRY_ASSIGN(AnimationClip clip, ReadClip(data.animations[a], joint_of, budget));
    if (!clip.tracks.empty()) {
      clips.push_back(std::move(clip));
    }
  }
  if (clips.empty()) {
    return Malformed("no animation clips matched skeleton joints");
  }
  SortClipsByRelevance(clips);
  return clips;
}

} /* namespace mosaic::assets::detail */

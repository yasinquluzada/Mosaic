/* Development-only source-format importer (.fbx, .obj, ...). This is the sole
   translation unit built with exceptions: Assimp reports errors by throwing. */

#include "mesh_import_internal.hpp"

#include <mosaic/base/hash.hpp>

#include <mosaic/assets/assets.hpp>
#include <mosaic/base/path_arg.hpp>

#include <assimp/IOStream.hpp>
#include <assimp/IOSystem.hpp>
#include <assimp/Importer.hpp>
#include <assimp/config.h>
#include <assimp/material.h>
#include <assimp/postprocess.h>
#include <assimp/scene.h>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mosaic::assets::detail {
namespace {

constexpr unsigned int kAssimpImportFlags =
    aiProcess_Triangulate | aiProcess_GenSmoothNormals | aiProcess_CalcTangentSpace |
    aiProcess_FlipUVs | aiProcess_JoinIdenticalVertices | aiProcess_LimitBoneWeights;

/* Decoded images of one import together; the rest is left out. */
constexpr u64 kMaxImportedPixels = 8u * kMaxImagePixels;
constexpr u64 kMaxVertices = u64{1} << 24u;
constexpr u64 kMaxIndices = u64{1} << 26u;
constexpr std::size_t kMaxSubmeshes = 65536u;
constexpr std::size_t kMaxJoints = std::size_t{1} << 16u;
constexpr u64 kMaxKeyframes = u64{1} << 24u;

[[nodiscard]] bool IsFiniteVec3(const glm::vec3 &v) noexcept {
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

[[nodiscard]] bool IsFiniteMat4(const glm::mat4 &m) noexcept {
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      if (!std::isfinite(m[c][r])) {
        return false;
      }
    }
  }
  return true;
}

[[nodiscard]] bool IsPathWithinBaseDir(const std::filesystem::path &base_norm,
                                       const std::filesystem::path &resolved_norm) {
  if (resolved_norm.empty() || resolved_norm.is_absolute() || resolved_norm.has_root_name() ||
      resolved_norm.has_root_directory()) {
    return false;
  }
  auto base_it = base_norm.begin();
  auto res_it = resolved_norm.begin();
  for (; base_it != base_norm.end(); ++base_it) {
    if (base_it->empty() || *base_it == ".") {
      continue;
    }
    if (res_it == resolved_norm.end() || *res_it != *base_it) {
      return false;
    }
    ++res_it;
  }
  for (; res_it != resolved_norm.end(); ++res_it) {
    if (*res_it == "..") {
      return false;
    }
  }
  return true;
}

/* Reads a file that a document names, relative to the document. Exporters often
   write paths of the author's machine, so a file of that name next to the
   document serves as well. Empty when there is neither. */
[[nodiscard]] std::vector<u8> ReadNamedFile(const UriSource &source, std::string name) {
  if (source.assets == nullptr || name.empty()) {
    return {};
  }
  std::ranges::replace(name, '\\', '/');
  const auto base = PathFromUtf8<std::filesystem::path>(source.base_dir).lexically_normal();
  const std::string file_name = name.substr(name.rfind('/') + 1u);
  for (const std::string &candidate : {name, file_name}) {
    if (candidate.empty() || candidate.front() == '/' || candidate.find(':') != std::string::npos ||
        candidate.find('\0') != std::string::npos) {
      continue;
    }
    const auto path = (base / PathFromUtf8<std::filesystem::path>(candidate)).lexically_normal();
    if (!IsPathWithinBaseDir(base, path)) {
      continue;
    }
    const std::u8string text = path.generic_u8string();
    if (auto bytes =
            source.assets->ReadBytes({reinterpret_cast<const char *>(text.data()), text.size()})) {
      return std::move(*bytes);
    }
  }
  return {};
}

class MemoryStream final : public Assimp::IOStream {
public:
  explicit MemoryStream(std::vector<u8> bytes) : bytes_(std::move(bytes)) {}

  size_t Read(void *out, size_t size, size_t count) override {
    const size_t whole = size == 0u ? 0u : std::min(count, (bytes_.size() - at_) / size);
    if (whole != 0u) {
      std::memcpy(out, bytes_.data() + at_, whole * size);
      at_ += whole * size;
    }
    return whole;
  }
  size_t Write(const void *, size_t, size_t) override { return 0u; }
  aiReturn Seek(size_t offset, aiOrigin origin) override {
    const size_t from = origin == aiOrigin_SET ? 0u : origin == aiOrigin_CUR ? at_ : bytes_.size();
    const size_t to = from + offset; /* a negative offset wraps round */
    if (to > bytes_.size()) {
      return aiReturn_FAILURE;
    }
    at_ = to;
    return aiReturn_SUCCESS;
  }
  size_t Tell() const override { return at_; }
  size_t FileSize() const override { return bytes_.size(); }
  void Flush() override {}

private:
  std::vector<u8> bytes_;
  size_t at_ = 0u;
};

/* Gives Assimp the files beside the document, such as an .mtl, and nothing else:
   its own file system would read whatever path an untrusted file names. */
class SourceFiles final : public Assimp::IOSystem {
public:
  explicit SourceFiles(const UriSource &source) : source_(source) {}

  bool Exists(const char *name) const override { return !ReadNamedFile(source_, name).empty(); }
  char getOsSeparator() const override { return '/'; }
  Assimp::IOStream *Open(const char *name, const char *mode) override {
    std::vector<u8> bytes;
    if (mode != nullptr && mode[0] == 'r') {
      bytes = ReadNamedFile(source_, name);
    }
    return bytes.empty() ? nullptr : new MemoryStream(std::move(bytes));
  }
  void Close(Assimp::IOStream *stream) override { delete stream; }

private:
  UriSource source_;
};

void ConfigureAssimpImporter(Assimp::Importer &importer, const UriSource &source) {
  importer.SetPropertyBool(AI_CONFIG_IMPORT_FBX_PRESERVE_PIVOTS, false);
  importer.SetIOHandler(new SourceFiles(source)); /* owned by the importer */
}

[[nodiscard]] glm::mat4 ToGlmMat4(const aiMatrix4x4 &m) noexcept {
  glm::mat4 out;
  out[0][0] = m.a1;
  out[1][0] = m.a2;
  out[2][0] = m.a3;
  out[3][0] = m.a4;
  out[0][1] = m.b1;
  out[1][1] = m.b2;
  out[2][1] = m.b3;
  out[3][1] = m.b4;
  out[0][2] = m.c1;
  out[1][2] = m.c2;
  out[2][2] = m.c3;
  out[3][2] = m.c4;
  out[0][3] = m.d1;
  out[1][3] = m.d2;
  out[2][3] = m.d3;
  out[3][3] = m.d4;
  return out;
}

[[nodiscard]] glm::vec3 ToGlmVec3(const aiVector3D &v) noexcept { return glm::vec3(v.x, v.y, v.z); }

[[nodiscard]] glm::quat ToGlmQuat(const aiQuaternion &q) noexcept {
  const glm::quat raw(q.w, q.x, q.y, q.z);
  const f32 len = glm::length(raw);
  if (len > 1e-7f && std::isfinite(len)) {
    return raw / len;
  }
  return glm::quat(1.0f, 0.0f, 0.0f, 0.0f);
}

[[nodiscard]] glm::mat4 DecomposeLocalBindPose(const aiMatrix4x4 &m) noexcept {
  aiVector3D ai_scl;
  aiQuaternion ai_rot;
  aiVector3D ai_pos;
  m.Decompose(ai_scl, ai_rot, ai_pos);

  const glm::vec3 pos = ToGlmVec3(ai_pos);
  const glm::quat rot = ToGlmQuat(ai_rot);
  const glm::vec3 scl = ToGlmVec3(ai_scl);

  if (!IsFiniteVec3(pos) || !IsFiniteVec3(scl)) {
    const glm::mat4 raw = ToGlmMat4(m);
    return IsFiniteMat4(raw) ? raw : glm::mat4(1.0f);
  }

  const glm::mat4 composed =
      glm::translate(glm::mat4(1.0f), pos) * glm::mat4_cast(rot) * glm::scale(glm::mat4(1.0f), scl);
  return IsFiniteMat4(composed) ? composed : glm::mat4(1.0f);
}

bool MarkNeededNodes(const aiNode *node, const mosaic::base::StringMap<glm::mat4> &bone_offsets,
                     std::unordered_set<const aiNode *> &needed) {
  if (node == nullptr) {
    return false;
  }

  bool required = bone_offsets.contains(node->mName.C_Str());
  for (unsigned int c = 0u; c < node->mNumChildren; ++c) {
    if (MarkNeededNodes(node->mChildren[c], bone_offsets, needed)) {
      required = true;
    }
  }

  if (required) {
    needed.insert(node);
  }
  return required;
}

void CollectSkeletonNodes(const aiNode *node, i32 parent_joint_index,
                          const std::unordered_set<const aiNode *> &needed,
                          const mosaic::base::StringMap<glm::mat4> &bone_offsets,
                          SkeletonAsset &skel, mosaic::base::StringMap<u32> &name_to_joint) {
  if (node == nullptr || !needed.contains(node) || skel.joint_names.size() >= kMaxJoints) {
    return;
  }

  const u32 joint_idx = static_cast<u32>(skel.joint_names.size());
  std::string name = node->mName.C_Str();

  skel.joint_names.push_back(name);
  skel.parent_indices.push_back(parent_joint_index);

  const auto offset_it = bone_offsets.find(name);
  const glm::mat4 offset = (offset_it != bone_offsets.end() && IsFiniteMat4(offset_it->second))
                               ? offset_it->second
                               : glm::mat4(1.0f);
  skel.inverse_bind_matrices.push_back(offset);
  skel.local_bind_poses.push_back(DecomposeLocalBindPose(node->mTransformation));

  name_to_joint.try_emplace(std::move(name), joint_idx);

  for (unsigned int c = 0u; c < node->mNumChildren; ++c) {
    CollectSkeletonNodes(node->mChildren[c], static_cast<i32>(joint_idx), needed, bone_offsets,
                         skel, name_to_joint);
  }
}

void ExtractSkeletonAndAnimations(const aiScene *scene, const std::vector<u32> &mesh_base_vertices,
                                  const std::vector<bool> &mesh_included, LoadedMesh &result) {
  mosaic::base::StringMap<glm::mat4> bone_offsets;
  for (unsigned int m = 0u; m < scene->mNumMeshes; ++m) {
    if (!mesh_included[m]) {
      continue;
    }
    const aiMesh *mesh = scene->mMeshes[m];
    if (mesh == nullptr || mesh->mNumBones == 0u || mesh->mBones == nullptr) {
      continue;
    }
    for (unsigned int b = 0u; b < mesh->mNumBones; ++b) {
      const aiBone *bone = mesh->mBones[b];
      if (bone == nullptr) {
        continue;
      }
      if (bone_offsets.size() >= kMaxJoints && !bone_offsets.contains(bone->mName.C_Str())) {
        continue;
      }
      const glm::mat4 offset = ToGlmMat4(bone->mOffsetMatrix);
      bone_offsets.try_emplace(bone->mName.C_Str(),
                               IsFiniteMat4(offset) ? offset : glm::mat4(1.0f));
    }
  }

  if (bone_offsets.empty()) {
    return;
  }

  SkeletonAsset skel;
  mosaic::base::StringMap<u32> name_to_joint;

  if (scene->mRootNode != nullptr) {
    std::unordered_set<const aiNode *> needed;
    (void)MarkNeededNodes(scene->mRootNode, bone_offsets, needed);
    CollectSkeletonNodes(scene->mRootNode, -1, needed, bone_offsets, skel, name_to_joint);

    const glm::mat4 root_xform = ToGlmMat4(scene->mRootNode->mTransformation);
    const f32 det = IsFiniteMat4(root_xform) ? glm::determinant(root_xform) : 0.0f;
    skel.global_inverse =
        (std::fabs(det) > 1e-8f && std::isfinite(det)) ? glm::inverse(root_xform) : glm::mat4(1.0f);
  }

  /* Append any referenced bone whose node was absent from the scene hierarchy.
   */
  for (const auto &[bone_name, offset] : bone_offsets) {
    if (name_to_joint.contains(bone_name) || skel.joint_names.size() >= kMaxJoints) {
      continue;
    }
    const u32 joint_idx = static_cast<u32>(skel.joint_names.size());
    skel.joint_names.push_back(bone_name);
    skel.parent_indices.push_back(-1);
    skel.inverse_bind_matrices.push_back(offset);
    skel.local_bind_poses.push_back(glm::mat4(1.0f));
    name_to_joint.emplace(bone_name, joint_idx);
  }

  if (skel.joint_names.empty()) {
    return;
  }

  /* Gather per-vertex top-4 influences across all included meshes. */
  std::vector<VertexInfluences> raw_weights(result.vertices.size());
  for (unsigned int m = 0u; m < scene->mNumMeshes; ++m) {
    if (!mesh_included[m]) {
      continue;
    }
    const aiMesh *mesh = scene->mMeshes[m];
    if (mesh == nullptr || mesh->mNumBones == 0u || mesh->mBones == nullptr) {
      continue;
    }
    const u32 base_vertex = mesh_base_vertices[m];
    for (unsigned int b = 0u; b < mesh->mNumBones; ++b) {
      const aiBone *bone = mesh->mBones[b];
      if (bone == nullptr || bone->mWeights == nullptr) {
        continue;
      }
      const auto jt = name_to_joint.find(bone->mName.C_Str());
      if (jt == name_to_joint.end() || jt->second > 0xFFFFu) {
        continue;
      }
      const u16 joint_idx = static_cast<u16>(jt->second);
      for (unsigned int w = 0u; w < bone->mNumWeights; ++w) {
        const aiVertexWeight &vw = bone->mWeights[w];
        if (vw.mVertexId >= mesh->mNumVertices || !std::isfinite(vw.mWeight)) {
          continue;
        }
        const u32 global_v = base_vertex + vw.mVertexId;
        if (global_v < raw_weights.size()) {
          raw_weights[global_v].Add(joint_idx, vw.mWeight);
        }
      }
    }
  }

  result.skin_weights.resize(result.vertices.size());
  for (size_t v = 0u; v < raw_weights.size(); ++v) {
    result.skin_weights[v] = raw_weights[v].Quantize();
  }

  /* Eagerly populate bind_trs_cache on the load thread before sharing the
     skeleton across animation/render threads. */
  (void)skel.EnsureBindTrsCache();
  result.skeleton = std::move(skel);

  /* Extract animation clips targeting joints in the built skeleton. */
  if (scene->mNumAnimations == 0u || scene->mAnimations == nullptr) {
    return;
  }

  std::unordered_map<std::string_view, u32> stripped_to_joint;
  stripped_to_joint.reserve(result.skeleton->joint_names.size());
  for (u32 i = 0u; i < static_cast<u32>(result.skeleton->joint_names.size()); ++i) {
    stripped_to_joint.emplace(StripBoneNamespace(result.skeleton->joint_names[i]), i);
  }

  u64 keyframe_budget = 0ull;
  result.clips.reserve(scene->mNumAnimations);
  for (unsigned int a = 0u; a < scene->mNumAnimations; ++a) {
    const aiAnimation *anim = scene->mAnimations[a];
    if (anim == nullptr) {
      continue;
    }

    const double tps = (std::isfinite(anim->mTicksPerSecond) && anim->mTicksPerSecond > 0.0)
                           ? anim->mTicksPerSecond
                           : 25.0;
    const f32 raw_duration = static_cast<f32>(anim->mDuration / tps);

    AnimationClip clip;
    clip.name = anim->mName.C_Str();
    clip.duration = (std::isfinite(raw_duration) && raw_duration >= 0.0f) ? raw_duration : 0.0f;

    if (anim->mNumChannels > 0u && anim->mChannels != nullptr) {
      clip.tracks.reserve(anim->mNumChannels);
      for (unsigned int c = 0u; c < anim->mNumChannels; ++c) {
        const aiNodeAnim *ch = anim->mChannels[c];
        if (ch == nullptr) {
          continue;
        }
        const char *raw_name = ch->mNodeName.C_Str();
        u32 joint_index = 0u;
        if (auto jt = name_to_joint.find(raw_name); jt != name_to_joint.end()) {
          joint_index = jt->second;
        } else if (auto st = stripped_to_joint.find(StripBoneNamespace(raw_name));
                   st != stripped_to_joint.end()) {
          joint_index = st->second;
        } else {
          continue;
        }

        JointTrack track;
        track.joint_index = joint_index;

        if (ch->mNumPositionKeys > 0u && ch->mPositionKeys != nullptr) {
          const u64 count = std::min<u64>(ch->mNumPositionKeys, kMaxKeyframes - keyframe_budget);
          keyframe_budget += count;
          track.pos_times.reserve(static_cast<size_t>(count));
          track.positions.reserve(static_cast<size_t>(count));
          for (u64 k = 0u; k < count; ++k) {
            const f32 t = static_cast<f32>(ch->mPositionKeys[k].mTime / tps);
            const glm::vec3 v = ToGlmVec3(ch->mPositionKeys[k].mValue);
            if (std::isfinite(t) && IsFiniteVec3(v)) {
              track.pos_times.push_back(t);
              track.positions.push_back(v);
            }
          }
        }

        if (ch->mNumRotationKeys > 0u && ch->mRotationKeys != nullptr) {
          const u64 count = std::min<u64>(ch->mNumRotationKeys, kMaxKeyframes - keyframe_budget);
          keyframe_budget += count;
          track.rot_times.reserve(static_cast<size_t>(count));
          track.rotations.reserve(static_cast<size_t>(count));
          for (u64 k = 0u; k < count; ++k) {
            const f32 t = static_cast<f32>(ch->mRotationKeys[k].mTime / tps);
            if (std::isfinite(t)) {
              track.rot_times.push_back(t);
              track.rotations.push_back(ToGlmQuat(ch->mRotationKeys[k].mValue));
            }
          }
        }

        if (ch->mNumScalingKeys > 0u && ch->mScalingKeys != nullptr) {
          const u64 count = std::min<u64>(ch->mNumScalingKeys, kMaxKeyframes - keyframe_budget);
          keyframe_budget += count;
          track.scl_times.reserve(static_cast<size_t>(count));
          track.scales.reserve(static_cast<size_t>(count));
          for (u64 k = 0u; k < count; ++k) {
            const f32 t = static_cast<f32>(ch->mScalingKeys[k].mTime / tps);
            const glm::vec3 v = ToGlmVec3(ch->mScalingKeys[k].mValue);
            if (std::isfinite(t) && IsFiniteVec3(v)) {
              track.scl_times.push_back(t);
              track.scales.push_back(v);
            }
          }
        }

        clip.tracks.push_back(std::move(track));
      }
    }

    result.clips.push_back(std::move(clip));
  }
}

[[nodiscard]] std::optional<DecodedImage> TryDecodeEmbeddedTexture(const aiScene *scene,
                                                                   const aiString &tex_path) {
  if (scene == nullptr || tex_path.length == 0u) {
    return std::nullopt;
  }

  const aiTexture *tex = scene->GetEmbeddedTexture(tex_path.C_Str());
  if (tex == nullptr || tex->pcData == nullptr || tex->mWidth == 0u) {
    return std::nullopt;
  }

  if (tex->mHeight == 0u) {
    /* Compressed image bytes (PNG, JPEG, etc.) of length mWidth. */
    const auto *bytes = reinterpret_cast<const u8 *>(tex->pcData);
    auto decoded =
        DecodeImageFromMemory(std::span<const u8>(bytes, static_cast<size_t>(tex->mWidth)), false);
    if (!decoded.has_value()) {
      return std::nullopt;
    }
    return std::move(*decoded);
  }

  /* Raw uncompressed aiTexel buffer (b, g, r, a) converted to RGBA8. */
  const u64 pixel_count = static_cast<u64>(tex->mWidth) * static_cast<u64>(tex->mHeight);
  if (pixel_count == 0u || pixel_count > kMaxImagePixels || tex->mWidth > kMaxImageDimension ||
      tex->mHeight > kMaxImageDimension) {
    return std::nullopt;
  }

  DecodedImage img;
  img.width = static_cast<u32>(tex->mWidth);
  img.height = static_cast<u32>(tex->mHeight);
  img.channels = 4u;
  img.pixels.resize(static_cast<size_t>(pixel_count * 4u));

  for (u64 i = 0u; i < pixel_count; ++i) {
    const aiTexel &px = tex->pcData[i];
    const size_t dst = static_cast<size_t>(i * 4u);
    img.pixels[dst + 0u] = px.r;
    img.pixels[dst + 1u] = px.g;
    img.pixels[dst + 2u] = px.b;
    img.pixels[dst + 3u] = px.a;
  }
  return img;
}

[[nodiscard]] bool TryGetFirstTexturePath(const aiMaterial *mat,
                                          std::span<const aiTextureType> types,
                                          aiString &out_path) {
  for (const aiTextureType type : types) {
    if (mat->GetTextureCount(type) > 0u &&
        mat->GetTexture(type, 0u, &out_path) == aiReturn_SUCCESS && out_path.length > 0u) {
      return true;
    }
  }
  return false;
}

/* Decodes the textures that materials name, each once: embedded ones, and files
   next to the document. */
class TextureSource {
public:
  TextureSource(const aiScene *scene, const UriSource &source) : scene_(scene), source_(source) {}

  [[nodiscard]] std::optional<DecodedImage> Load(const aiString &path) {
    const auto [entry, added] = images_.try_emplace(path.C_Str());
    std::optional<DecodedImage> &image = entry->second;
    if (added) {
      image = TryDecodeEmbeddedTexture(scene_, path);
      if (!image) {
        const std::vector<u8> bytes = ReadNamedFile(source_, path.C_Str());
        if (auto decoded = DecodeImageFromMemory(bytes, false); !bytes.empty() && decoded) {
          image = std::move(*decoded);
        }
      }
    }
    if (!image) {
      return std::nullopt;
    }
    const u64 pixels = u64{image->width} * image->height;
    if (pixels > kMaxImportedPixels - used_pixels_) {
      return std::nullopt;
    }
    used_pixels_ += pixels;
    return image;
  }

private:
  const aiScene *scene_;
  const UriSource &source_;
  std::unordered_map<std::string, std::optional<DecodedImage>> images_;
  u64 used_pixels_ = 0u;
};

/* An .obj names height maps and normal maps alike; a height map has no color. */
[[nodiscard]] bool IsGray(const DecodedImage &image) noexcept {
  if (image.channels < 3u) {
    return true;
  }
  for (size_t i = 0u; i + 2u < image.pixels.size(); i += image.channels) {
    if (image.pixels[i] != image.pixels[i + 1u] || image.pixels[i] != image.pixels[i + 2u]) {
      return false;
    }
  }
  return true;
}

/* Whether one texture holds occlusion, roughness and metalness in its channels,
   as the renderer reads it, and not a value of its own for each. */
[[nodiscard]] bool IsPackedOrm(const aiMaterial *mat) {
  aiString metalness;
  aiString roughness;
  return mat->GetTexture(aiTextureType_METALNESS, 0u, &metalness) == aiReturn_SUCCESS &&
         mat->GetTexture(aiTextureType_DIFFUSE_ROUGHNESS, 0u, &roughness) == aiReturn_SUCCESS &&
         metalness == roughness;
}

void ExtractMaterials(const aiScene *scene, const UriSource &source, LoadedMesh &result) {
  if (scene == nullptr || scene->mNumMaterials == 0u || scene->mMaterials == nullptr) {
    return;
  }

  static constexpr aiTextureType kAlbedoTypes[] = {
      aiTextureType_BASE_COLOR,
      aiTextureType_DIFFUSE,
  };
  static constexpr aiTextureType kNormalTypes[] = {
      aiTextureType_NORMALS,
      aiTextureType_HEIGHT,
  };
  static constexpr aiTextureType kOrmTypes[] = {
      aiTextureType_UNKNOWN,  aiTextureType_METALNESS,         aiTextureType_DIFFUSE_ROUGHNESS,
      aiTextureType_SPECULAR, aiTextureType_AMBIENT_OCCLUSION,
  };

  TextureSource textures(scene, source);
  result.materials.reserve(scene->mNumMaterials);
  for (unsigned int i = 0u; i < scene->mNumMaterials; ++i) {
    ImportedMaterial out;
    const aiMaterial *mat = scene->mMaterials[i];
    if (mat == nullptr) {
      result.materials.push_back(std::move(out));
      continue;
    }

    aiString mat_name;
    if (mat->Get(AI_MATKEY_NAME, mat_name) == aiReturn_SUCCESS) {
      out.name = mat_name.C_Str();
    }

    aiColor4D base_color(1.0f, 1.0f, 1.0f, 1.0f);
    if (mat->Get(AI_MATKEY_BASE_COLOR, base_color) == aiReturn_SUCCESS ||
        mat->Get(AI_MATKEY_COLOR_DIFFUSE, base_color) == aiReturn_SUCCESS) {
      if (std::isfinite(base_color.r)) {
        out.base_color_factor[0] = base_color.r;
      }
      if (std::isfinite(base_color.g)) {
        out.base_color_factor[1] = base_color.g;
      }
      if (std::isfinite(base_color.b)) {
        out.base_color_factor[2] = base_color.b;
      }
      if (std::isfinite(base_color.a)) {
        out.base_color_factor[3] = base_color.a;
      }
    }

    f32 metallic = 0.0f;
    if (mat->Get(AI_MATKEY_METALLIC_FACTOR, metallic) == aiReturn_SUCCESS &&
        std::isfinite(metallic)) {
      out.metallic_factor = std::clamp(metallic, 0.0f, 1.0f);
    }

    f32 roughness = 0.5f;
    if (mat->Get(AI_MATKEY_ROUGHNESS_FACTOR, roughness) == aiReturn_SUCCESS &&
        std::isfinite(roughness)) {
      out.roughness_factor = std::clamp(roughness, 0.04f, 1.0f);
    }

    aiColor3D emissive(0.0f, 0.0f, 0.0f);
    if (mat->Get(AI_MATKEY_COLOR_EMISSIVE, emissive) == aiReturn_SUCCESS) {
      if (std::isfinite(emissive.r)) {
        out.emissive_factor[0] = emissive.r;
      }
      if (std::isfinite(emissive.g)) {
        out.emissive_factor[1] = emissive.g;
      }
      if (std::isfinite(emissive.b)) {
        out.emissive_factor[2] = emissive.b;
      }
    }

    aiString tex_path;
    if (TryGetFirstTexturePath(mat, kAlbedoTypes, tex_path)) {
      out.albedo_texture_path = tex_path.C_Str();
      out.albedo_image = textures.Load(tex_path);
    }

    tex_path.Clear();
    if (TryGetFirstTexturePath(mat, kNormalTypes, tex_path)) {
      out.normal_texture_path = tex_path.C_Str();
      out.normal_image = textures.Load(tex_path);
      if (out.normal_image && IsGray(*out.normal_image)) {
        out.normal_image.reset();
      }
    }

    tex_path.Clear();
    if (TryGetFirstTexturePath(mat, kOrmTypes, tex_path)) {
      out.orm_texture_path = tex_path.C_Str();
      if (IsPackedOrm(mat)) {
        out.orm_image = textures.Load(tex_path);
      }
    }

    result.materials.push_back(std::move(out));
  }
}

std::vector<AnimationClip> ExtractClipsForSkeleton(const aiScene *scene,
                                                   const SkeletonAsset &target_skeleton) {
  std::vector<AnimationClip> clips;
  if (scene == nullptr || scene->mNumAnimations == 0u || scene->mAnimations == nullptr) {
    return clips;
  }

  const JointNameMap joints(target_skeleton);

  u64 keyframe_budget = 0ull;
  clips.reserve(scene->mNumAnimations);
  for (unsigned int a = 0u; a < scene->mNumAnimations; ++a) {
    const aiAnimation *anim = scene->mAnimations[a];
    if (anim == nullptr) {
      continue;
    }

    const double tps = (std::isfinite(anim->mTicksPerSecond) && anim->mTicksPerSecond > 0.0)
                           ? anim->mTicksPerSecond
                           : 25.0;
    const f32 raw_duration = static_cast<f32>(anim->mDuration / tps);

    AnimationClip clip;
    clip.name = anim->mName.C_Str();
    clip.duration = (std::isfinite(raw_duration) && raw_duration >= 0.0f) ? raw_duration : 0.0f;

    if (anim->mNumChannels > 0u && anim->mChannels != nullptr) {
      clip.tracks.reserve(anim->mNumChannels);
      for (unsigned int c = 0u; c < anim->mNumChannels; ++c) {
        const aiNodeAnim *ch = anim->mChannels[c];
        if (ch == nullptr) {
          continue;
        }
        const char *raw_name = ch->mNodeName.C_Str();
        const u32 *joint = joints.Find(raw_name);
        if (joint == nullptr) {
          continue;
        }

        JointTrack track;
        track.joint_index = *joint;

        if (ch->mNumPositionKeys > 0u && ch->mPositionKeys != nullptr) {
          const u64 count = std::min<u64>(ch->mNumPositionKeys, kMaxKeyframes - keyframe_budget);
          keyframe_budget += count;
          track.pos_times.reserve(static_cast<size_t>(count));
          track.positions.reserve(static_cast<size_t>(count));
          for (u64 k = 0u; k < count; ++k) {
            const f32 t = static_cast<f32>(ch->mPositionKeys[k].mTime / tps);
            const glm::vec3 v = ToGlmVec3(ch->mPositionKeys[k].mValue);
            if (std::isfinite(t) && IsFiniteVec3(v)) {
              track.pos_times.push_back(t);
              track.positions.push_back(v);
            }
          }
        }

        if (ch->mNumRotationKeys > 0u && ch->mRotationKeys != nullptr) {
          const u64 count = std::min<u64>(ch->mNumRotationKeys, kMaxKeyframes - keyframe_budget);
          keyframe_budget += count;
          track.rot_times.reserve(static_cast<size_t>(count));
          track.rotations.reserve(static_cast<size_t>(count));
          for (u64 k = 0u; k < count; ++k) {
            const f32 t = static_cast<f32>(ch->mRotationKeys[k].mTime / tps);
            if (std::isfinite(t)) {
              track.rot_times.push_back(t);
              track.rotations.push_back(ToGlmQuat(ch->mRotationKeys[k].mValue));
            }
          }
        }

        if (ch->mNumScalingKeys > 0u && ch->mScalingKeys != nullptr) {
          const u64 count = std::min<u64>(ch->mNumScalingKeys, kMaxKeyframes - keyframe_budget);
          keyframe_budget += count;
          track.scl_times.reserve(static_cast<size_t>(count));
          track.scales.reserve(static_cast<size_t>(count));
          for (u64 k = 0u; k < count; ++k) {
            const f32 t = static_cast<f32>(ch->mScalingKeys[k].mTime / tps);
            const glm::vec3 v = ToGlmVec3(ch->mScalingKeys[k].mValue);
            if (std::isfinite(t) && IsFiniteVec3(v)) {
              track.scl_times.push_back(t);
              track.scales.push_back(v);
            }
          }
        }

        clip.tracks.push_back(std::move(track));
      }
    }

    if (!clip.tracks.empty()) {
      clips.push_back(std::move(clip));
    }
  }

  SortClipsByRelevance(clips);
  return clips;
}

[[nodiscard]] std::expected<LoadedMesh, mosaic::Error>
ExtractLoadedMesh(const aiScene *scene, const Assimp::Importer &importer, const UriSource &source) {
  if (scene == nullptr || scene->mNumMeshes == 0u || scene->mMeshes == nullptr) {
    const char *err = importer.GetErrorString();
    std::string msg = "MeshLoader: Assimp failed to load scene";
    if (err != nullptr && err[0] != '\0') {
      msg += ": ";
      msg += err;
    }
    return std::unexpected(mosaic::Error{mosaic::ErrorCategory::ParseFailure, std::move(msg)});
  }

  /* Validate the tree iteratively before the two recursive skeleton walks. */
  if (scene->mRootNode) {
    constexpr size_t limit = 1'000'000;
    std::vector<std::pair<const aiNode *, u32>> pending{{scene->mRootNode, 1u}};
    std::unordered_set<const aiNode *> seen;
    while (!pending.empty()) {
      auto [node, depth] = pending.back();
      pending.pop_back();
      if (!node || depth > 128u || !seen.insert(node).second ||
          (node->mNumChildren && !node->mChildren) ||
          seen.size() + pending.size() + node->mNumChildren > limit)
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "Invalid or excessive mesh hierarchy"});
      for (unsigned i = 0; i < node->mNumChildren; ++i)
        pending.emplace_back(node->mChildren[i], depth + 1u);
    }
  }
  LoadedMesh result;
  std::vector<u32> mesh_base_vertices(scene->mNumMeshes, 0u);
  std::vector<bool> mesh_included(scene->mNumMeshes, false);
  bool has_bones = false;

  for (unsigned int m = 0u; m < scene->mNumMeshes; ++m) {
    const aiMesh *mesh = scene->mMeshes[m];
    if (mesh != nullptr && mesh->mNumBones > 0u && mesh->mBones != nullptr) {
      has_bones = true;
      break;
    }
  }

  struct MeshInstance {
    unsigned int mesh_index = 0u;
    glm::mat4 world_xform{1.0f};
    std::string node_name;
  };
  std::vector<MeshInstance> instances;

  if (!has_bones && scene->mRootNode != nullptr) {
    /* Walk the scene graph iteratively so multi-node scenes (Bistro, Sponza,
       glTF levels) get their exact world transforms and node instancing. */
    std::vector<std::pair<const aiNode *, glm::mat4>> stack;
    stack.emplace_back(scene->mRootNode, glm::mat4(1.0f));
    while (!stack.empty()) {
      const auto [node, parent_mat] = stack.back();
      stack.pop_back();
      if (node == nullptr) {
        continue;
      }
      const glm::mat4 local_mat = ToGlmMat4(node->mTransformation);
      const glm::mat4 world_mat = IsFiniteMat4(local_mat) ? (parent_mat * local_mat) : parent_mat;
      for (unsigned int i = 0u; i < node->mNumMeshes; ++i) {
        const unsigned int mi = node->mMeshes[i];
        if (mi < scene->mNumMeshes) {
          if (instances.size() >= kMaxSubmeshes) {
            return std::unexpected(
                Error{ErrorCategory::UnsupportedFormat, "MeshLoader: too many submeshes"});
          }
          instances.push_back(MeshInstance{
              .mesh_index = mi,
              .world_xform = IsFiniteMat4(world_mat) ? world_mat : glm::mat4(1.0f),
              .node_name = node->mName.C_Str(),
          });
        }
      }
      for (unsigned int c = node->mNumChildren; c > 0u; --c) {
        stack.emplace_back(node->mChildren[c - 1u], world_mat);
      }
    }
  } else {
    /* Skinned meshes stay in bind-pose space for skeleton/skinning evaluation. */
    if (scene->mNumMeshes > kMaxSubmeshes) {
      return std::unexpected(
          Error{ErrorCategory::UnsupportedFormat, "MeshLoader: too many submeshes"});
    }
    instances.reserve(scene->mNumMeshes);
    for (unsigned int m = 0u; m < scene->mNumMeshes; ++m) {
      instances.push_back(MeshInstance{.mesh_index = m, .world_xform = glm::mat4(1.0f)});
    }
  }

  /* Pre-sum vertex and index counts across all instances so buffers allocate once. */
  u64 total_vertices = 0ull;
  u64 total_indices = 0ull;
  std::size_t valid_submeshes = 0u;
  for (const auto &inst : instances) {
    const aiMesh *mesh = scene->mMeshes[inst.mesh_index];
    if (mesh == nullptr || mesh->mNumVertices == 0u || mesh->mNumFaces == 0u) {
      continue;
    }
    if (!mesh->mVertices || !mesh->mFaces ||
        (scene->mNumMaterials > 0u && mesh->mMaterialIndex >= scene->mNumMaterials) ||
        mesh->mNumVertices > kMaxVertices - total_vertices ||
        mesh->mNumFaces > (kMaxIndices - total_indices) / 3ull ||
        valid_submeshes >= kMaxSubmeshes) {
      return std::unexpected(
          Error{ErrorCategory::ParseFailure, "Invalid or excessive mesh ranges"});
    }
    total_vertices += mesh->mNumVertices;
    total_indices += static_cast<u64>(mesh->mNumFaces) * 3ull;
    ++valid_submeshes;
  }

  result.vertices.reserve(static_cast<std::size_t>(total_vertices));
  result.indices.reserve(static_cast<std::size_t>(total_indices));
  result.submeshes.reserve(valid_submeshes);

  for (const auto &inst : instances) {
    const unsigned int m = inst.mesh_index;
    const aiMesh *mesh = scene->mMeshes[m];
    if (mesh == nullptr || mesh->mNumVertices == 0u || mesh->mNumFaces == 0u) {
      continue;
    }

    const u32 base_vertex = static_cast<u32>(result.vertices.size());
    const u32 first_index = static_cast<u32>(result.indices.size());
    mesh_base_vertices[m] = base_vertex;
    mesh_included[m] = true;

    const glm::mat3 linear = glm::mat3(inst.world_xform);
    const f32 det = glm::determinant(linear);
    const bool flip_winding = (!has_bones && std::isfinite(det) && det < 0.0f);
    const glm::mat3 normal_mat = (std::isfinite(det) && std::abs(det) > 1e-8f)
                                     ? glm::transpose(glm::inverse(linear))
                                     : glm::mat3(1.0f);

    const bool has_normals = mesh->HasNormals();
    const bool has_uv0 = mesh->HasTextureCoords(0u);
    const bool has_tangents = mesh->HasTangentsAndBitangents();

    for (unsigned int v = 0u; v < mesh->mNumVertices; ++v) {
      MeshVertex vert;
      const aiVector3D &p = mesh->mVertices[v];
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        return std::unexpected(
            Error{ErrorCategory::ParseFailure, "MeshLoader: vertex position is not finite"});
      }
      if (!has_bones) {
        const glm::vec4 wp = inst.world_xform * glm::vec4(p.x, p.y, p.z, 1.0f);
        if (!std::isfinite(wp.x) || !std::isfinite(wp.y) || !std::isfinite(wp.z)) {
          return std::unexpected(
              Error{ErrorCategory::ParseFailure, "MeshLoader: transformed vertex is not finite"});
        }
        vert.px = wp.x;
        vert.py = wp.y;
        vert.pz = wp.z;
      } else {
        vert.px = p.x;
        vert.py = p.y;
        vert.pz = p.z;
      }

      if (has_normals) {
        const aiVector3D &n = mesh->mNormals[v];
        glm::vec3 wn =
            has_bones ? glm::vec3(n.x, n.y, n.z) : (normal_mat * glm::vec3(n.x, n.y, n.z));
        const f32 nlen = glm::length(wn);
        if (nlen > 1e-6f && std::isfinite(nlen)) {
          wn /= nlen;
        } else {
          wn = glm::vec3(0.0f, 1.0f, 0.0f);
        }
        vert.nx = wn.x;
        vert.ny = wn.y;
        vert.nz = wn.z;
      }

      if (has_uv0) {
        const aiVector3D &uv = mesh->mTextureCoords[0][v];
        vert.u = std::isfinite(uv.x) ? uv.x : 0.0f;
        vert.v = std::isfinite(uv.y) ? uv.y : 0.0f;
      }

      if (has_tangents) {
        const aiVector3D &t = mesh->mTangents[v];
        glm::vec3 wt = has_bones ? glm::vec3(t.x, t.y, t.z) : (linear * glm::vec3(t.x, t.y, t.z));
        const f32 tlen = glm::length(wt);
        if (tlen > 1e-6f && std::isfinite(tlen)) {
          wt /= tlen;
        } else {
          wt = glm::vec3(1.0f, 0.0f, 0.0f);
        }
        vert.tx = wt.x;
        vert.ty = wt.y;
        vert.tz = wt.z;

        if (has_normals) {
          const aiVector3D &n = mesh->mNormals[v];
          const aiVector3D &b = mesh->mBitangents[v];
          const f32 cx = n.y * t.z - n.z * t.y;
          const f32 cy = n.z * t.x - n.x * t.z;
          const f32 cz = n.x * t.y - n.y * t.x;
          const f32 handedness = cx * b.x + cy * b.y + cz * b.z;
          vert.tw =
              (std::isfinite(handedness) && (handedness < 0.0f) != flip_winding) ? -1.0f : 1.0f;
        }
      }

      result.vertices.push_back(vert);
    }

    u32 submesh_indices = 0u;
    for (unsigned int f = 0u; f < mesh->mNumFaces; ++f) {
      const aiFace &face = mesh->mFaces[f];
      if (face.mNumIndices != 3u) {
        continue;
      }
      if (!face.mIndices || face.mIndices[0] >= mesh->mNumVertices ||
          face.mIndices[1] >= mesh->mNumVertices || face.mIndices[2] >= mesh->mNumVertices)
        return std::unexpected(Error{ErrorCategory::ParseFailure, "Invalid mesh vertex index"});
      result.indices.push_back(base_vertex + face.mIndices[0]);
      if (flip_winding) {
        result.indices.push_back(base_vertex + face.mIndices[2]);
        result.indices.push_back(base_vertex + face.mIndices[1]);
      } else {
        result.indices.push_back(base_vertex + face.mIndices[1]);
        result.indices.push_back(base_vertex + face.mIndices[2]);
      }
      submesh_indices += 3u;
    }

    if (submesh_indices > 0u) {
      SubMesh sub;
      sub.name = !inst.node_name.empty() ? inst.node_name : mesh->mName.C_Str();
      sub.first_index = first_index;
      sub.index_count = submesh_indices;
      sub.material_index = mesh->mMaterialIndex;
      result.submeshes.push_back(std::move(sub));
    }
  }

  if (result.vertices.empty() || result.indices.empty()) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "MeshLoader: scene contained no valid triangulated geometry",
    });
  }

  ExtractMaterials(scene, source, result);

  if (has_bones) {
    ExtractSkeletonAndAnimations(scene, mesh_base_vertices, mesh_included, result);
  }

  return result;
}

} /* namespace */

Result<LoadedMesh> ImportMeshFromMemory(std::span<const u8> bytes, std::string_view format_hint,
                                        const UriSource &source) noexcept try {
  Assimp::Importer importer;
  ConfigureAssimpImporter(importer, source);
  const std::string hint(format_hint);
  const aiScene *scene =
      importer.ReadFileFromMemory(bytes.data(), bytes.size(), kAssimpImportFlags, hint.c_str());
  return ExtractLoadedMesh(scene, importer, source);
} catch (...) {
  return std::unexpected(mosaic::Error{mosaic::ErrorCategory::ParseFailure, "Import failed"});
}

namespace {

Result<std::vector<AnimationClip>> ClipsFromScene(const aiScene *scene,
                                                  const Assimp::Importer &importer,
                                                  const SkeletonAsset &target_skeleton) {
  if (scene == nullptr) {
    const char *err = importer.GetErrorString();
    std::string msg = "Assimp failed to read the animation source";
    if (err != nullptr && err[0] != '\0') {
      msg += ": ";
      msg += err;
    }
    return std::unexpected(mosaic::Error{mosaic::ErrorCategory::ParseFailure, std::move(msg)});
  }

  auto clips = ExtractClipsForSkeleton(scene, target_skeleton);
  if (clips.empty()) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "No animation clips matched skeleton joints",
    });
  }
  return clips;
}

} /* namespace */

Result<std::vector<AnimationClip>>
ImportClipsFromMemory(std::span<const u8> bytes, std::string_view format_hint,
                      const SkeletonAsset &target_skeleton) noexcept try {
  Assimp::Importer importer;
  ConfigureAssimpImporter(importer, {});
  const std::string hint(format_hint);
  const aiScene *scene = importer.ReadFileFromMemory(bytes.data(), bytes.size(),
                                                     aiProcess_LimitBoneWeights, hint.c_str());
  return ClipsFromScene(scene, importer, target_skeleton);
} catch (...) {
  return std::unexpected(mosaic::Error{mosaic::ErrorCategory::ParseFailure, "Import failed"});
}

} /* namespace mosaic::assets::detail */

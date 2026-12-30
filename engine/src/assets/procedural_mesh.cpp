#include <mosaic/assets/procedural_mesh.hpp>

#include <algorithm>
#include <cmath>
#include <numbers>

namespace mosaic::assets {
namespace {

constexpr f32 kPi = std::numbers::pi_v<f32>;
constexpr f32 kTwoPi = 2.0f * kPi;
constexpr u32 kMaxProceduralSubdivisions = 4096u;

[[nodiscard]] f32 SanitizePositiveDim(f32 value, f32 fallback) noexcept {
  return (std::isfinite(value) && value > 0.0f) ? value : fallback;
}

[[nodiscard]] MeshVertex MakeVertex(f32 px, f32 py, f32 pz, f32 nx, f32 ny, f32 nz, f32 u, f32 v,
                                    f32 tx, f32 ty, f32 tz, f32 tw) noexcept {
  MeshVertex vert;
  vert.px = px;
  vert.py = py;
  vert.pz = pz;
  vert.nx = nx;
  vert.ny = ny;
  vert.nz = nz;
  vert.u = u;
  vert.v = v;
  vert.tx = tx;
  vert.ty = ty;
  vert.tz = tz;
  vert.tw = tw;
  return vert;
}

void AppendQuadFace(LoadedMesh &mesh, const MeshVertex &v0, const MeshVertex &v1,
                    const MeshVertex &v2, const MeshVertex &v3) {
  const u32 base = static_cast<u32>(mesh.vertices.size());
  mesh.vertices.push_back(v0);
  mesh.vertices.push_back(v1);
  mesh.vertices.push_back(v2);
  mesh.vertices.push_back(v3);

  mesh.indices.push_back(base + 0u);
  mesh.indices.push_back(base + 1u);
  mesh.indices.push_back(base + 2u);
  mesh.indices.push_back(base + 0u);
  mesh.indices.push_back(base + 2u);
  mesh.indices.push_back(base + 3u);
}

void FinalizeSingleSubMesh(LoadedMesh &mesh, const char *name) {
  SubMesh sub;
  sub.name = name;
  sub.first_index = 0u;
  sub.index_count = static_cast<u32>(mesh.indices.size());
  sub.material_index = 0u;
  mesh.submeshes.push_back(std::move(sub));
}

} /* namespace */

LoadedMesh MakeBoxMesh(f32 sx, f32 sy, f32 sz) {
  const f32 hx = SanitizePositiveDim(sx, 1.0f) * 0.5f;
  const f32 hy = SanitizePositiveDim(sy, 1.0f) * 0.5f;
  const f32 hz = SanitizePositiveDim(sz, 1.0f) * 0.5f;

  LoadedMesh mesh;
  mesh.vertices.reserve(24u);
  mesh.indices.reserve(36u);

  /* +Z front face */
  AppendQuadFace(mesh,
                 MakeVertex(-hx, -hy, hz, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(hx, -hy, hz, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(hx, hy, hz, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(-hx, hy, hz, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f));

  /* -Z back face */
  AppendQuadFace(mesh,
                 MakeVertex(hx, -hy, -hz, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(-hx, -hy, -hz, 0.0f, 0.0f, -1.0f, 1.0f, 0.0f, -1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(-hx, hy, -hz, 0.0f, 0.0f, -1.0f, 1.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(hx, hy, -hz, 0.0f, 0.0f, -1.0f, 0.0f, 1.0f, -1.0f, 0.0f, 0.0f, 1.0f));

  /* +X right face */
  AppendQuadFace(mesh,
                 MakeVertex(hx, -hy, hz, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -1.0f, 1.0f),
                 MakeVertex(hx, -hy, -hz, 1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, -1.0f, 1.0f),
                 MakeVertex(hx, hy, -hz, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, -1.0f, 1.0f),
                 MakeVertex(hx, hy, hz, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f, 1.0f));

  /* -X left face */
  AppendQuadFace(mesh,
                 MakeVertex(-hx, -hy, -hz, -1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f),
                 MakeVertex(-hx, -hy, hz, -1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 1.0f),
                 MakeVertex(-hx, hy, hz, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f),
                 MakeVertex(-hx, hy, -hz, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f));

  /* +Y top face */
  AppendQuadFace(mesh,
                 MakeVertex(-hx, hy, hz, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(hx, hy, hz, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(hx, hy, -hz, 0.0f, 1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(-hx, hy, -hz, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f));

  /* -Y bottom face */
  AppendQuadFace(mesh,
                 MakeVertex(-hx, -hy, -hz, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(hx, -hy, -hz, 0.0f, -1.0f, 0.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(hx, -hy, hz, 0.0f, -1.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f),
                 MakeVertex(-hx, -hy, hz, 0.0f, -1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 0.0f, 1.0f));

  /* The faces above count v upward; UV origin is top-left, as in glTF. */
  for (MeshVertex &vert : mesh.vertices)
    vert.v = 1.0f - vert.v;

  FinalizeSingleSubMesh(mesh, "Box");
  return mesh;
}

LoadedMesh MakePlaneMesh(f32 width, f32 depth, u32 seg_x, u32 seg_z) {
  const f32 w = SanitizePositiveDim(width, 10.0f);
  const f32 d = SanitizePositiveDim(depth, 10.0f);
  const u32 sx = std::clamp(seg_x, 1u, kMaxProceduralSubdivisions);
  const u32 sz = std::clamp(seg_z, 1u, kMaxProceduralSubdivisions);

  const u32 cols = sx + 1u;
  const u32 rows = sz + 1u;

  LoadedMesh mesh;
  mesh.vertices.reserve(static_cast<size_t>(cols) * static_cast<size_t>(rows));
  mesh.indices.reserve(static_cast<size_t>(sx) * static_cast<size_t>(sz) * 6u);

  const f32 half_w = w * 0.5f;
  const f32 half_d = d * 0.5f;

  for (u32 iz = 0u; iz < rows; ++iz) {
    const f32 tz = static_cast<f32>(iz) / static_cast<f32>(sz);
    const f32 z = -half_d + tz * d;
    const f32 v = tz;

    for (u32 ix = 0u; ix < cols; ++ix) {
      const f32 u = static_cast<f32>(ix) / static_cast<f32>(sx);
      const f32 x = -half_w + u * w;

      /* Normal +Y, tangent +X, and -Z, away from the viewer, is up in the texture: w = +1. */
      mesh.vertices.push_back(
          MakeVertex(x, 0.0f, z, 0.0f, 1.0f, 0.0f, u, v, 1.0f, 0.0f, 0.0f, 1.0f));
    }
  }

  for (u32 iz = 0u; iz < sz; ++iz) {
    for (u32 ix = 0u; ix < sx; ++ix) {
      const u32 i00 = iz * cols + ix;
      const u32 i10 = i00 + 1u;
      const u32 i01 = (iz + 1u) * cols + ix;
      const u32 i11 = i01 + 1u;

      mesh.indices.push_back(i00);
      mesh.indices.push_back(i01);
      mesh.indices.push_back(i11);

      mesh.indices.push_back(i00);
      mesh.indices.push_back(i11);
      mesh.indices.push_back(i10);
    }
  }

  FinalizeSingleSubMesh(mesh, "Plane");
  return mesh;
}

LoadedMesh MakeSphereMesh(f32 radius, u32 slices, u32 stacks) {
  const f32 r = SanitizePositiveDim(radius, 0.5f);
  const u32 sl = std::clamp(slices, 3u, kMaxProceduralSubdivisions);
  const u32 st = std::clamp(stacks, 2u, kMaxProceduralSubdivisions);
  const u32 cols = sl + 1u;

  LoadedMesh mesh;
  mesh.vertices.reserve(static_cast<size_t>(st + 1u) * static_cast<size_t>(cols));
  mesh.indices.reserve(static_cast<size_t>(st) * static_cast<size_t>(sl) * 6u);

  for (u32 stack = 0u; stack <= st; ++stack) {
    const f32 v = static_cast<f32>(stack) / static_cast<f32>(st);
    const f32 phi = v * kPi;
    const f32 sin_phi = std::sin(phi);
    const f32 cos_phi = std::cos(phi);

    for (u32 slice = 0u; slice <= sl; ++slice) {
      const f32 u = static_cast<f32>(slice) / static_cast<f32>(sl);
      const f32 theta = u * kTwoPi;
      const f32 sin_theta = std::sin(theta);
      const f32 cos_theta = std::cos(theta);

      const f32 nx = sin_phi * cos_theta;
      const f32 ny = cos_phi;
      const f32 nz = sin_phi * sin_theta;

      /* u runs against theta, so that a texture seen from outside is not mirrored. */
      mesh.vertices.push_back(MakeVertex(r * nx, r * ny, r * nz, nx, ny, nz, 1.0f - u, v, sin_theta,
                                         0.0f, -cos_theta, 1.0f));
    }
  }

  for (u32 stack = 0u; stack < st; ++stack) {
    for (u32 slice = 0u; slice < sl; ++slice) {
      const u32 i00 = stack * cols + slice;
      const u32 i10 = i00 + 1u;
      const u32 i01 = (stack + 1u) * cols + slice;
      const u32 i11 = i01 + 1u;

      if (stack != 0u) {
        mesh.indices.push_back(i00);
        mesh.indices.push_back(i10);
        mesh.indices.push_back(i11);
      }

      if (stack + 1u != st) {
        mesh.indices.push_back(i00);
        mesh.indices.push_back(i11);
        mesh.indices.push_back(i01);
      }
    }
  }

  FinalizeSingleSubMesh(mesh, "Sphere");
  return mesh;
}

LoadedMesh MakeCylinderMesh(f32 radius, f32 height, u32 slices) {
  const f32 r = SanitizePositiveDim(radius, 0.5f);
  const f32 h = SanitizePositiveDim(height, 1.0f);
  const f32 half_h = h * 0.5f;
  const u32 sl = std::clamp(slices, 3u, kMaxProceduralSubdivisions);
  const u32 ring_verts = sl + 1u;

  LoadedMesh mesh;
  mesh.vertices.reserve(static_cast<size_t>(ring_verts) * 4u + 2u);
  mesh.indices.reserve(static_cast<size_t>(sl) * 12u);

  /* Side wall: top ring (v = 0) and bottom ring (v = 1). */
  const u32 side_top_base = static_cast<u32>(mesh.vertices.size());
  for (u32 s = 0u; s <= sl; ++s) {
    const f32 u = static_cast<f32>(s) / static_cast<f32>(sl);
    const f32 theta = u * kTwoPi;
    const f32 cos_t = std::cos(theta);
    const f32 sin_t = std::sin(theta);

    mesh.vertices.push_back(MakeVertex(r * cos_t, half_h, r * sin_t, cos_t, 0.0f, sin_t, 1.0f - u,
                                       0.0f, sin_t, 0.0f, -cos_t, 1.0f));
  }

  const u32 side_bot_base = static_cast<u32>(mesh.vertices.size());
  for (u32 s = 0u; s <= sl; ++s) {
    const f32 u = static_cast<f32>(s) / static_cast<f32>(sl);
    const f32 theta = u * kTwoPi;
    const f32 cos_t = std::cos(theta);
    const f32 sin_t = std::sin(theta);

    mesh.vertices.push_back(MakeVertex(r * cos_t, -half_h, r * sin_t, cos_t, 0.0f, sin_t, 1.0f - u,
                                       1.0f, sin_t, 0.0f, -cos_t, 1.0f));
  }

  for (u32 s = 0u; s < sl; ++s) {
    const u32 t0 = side_top_base + s;
    const u32 t1 = t0 + 1u;
    const u32 b0 = side_bot_base + s;
    const u32 b1 = b0 + 1u;

    mesh.indices.push_back(t0);
    mesh.indices.push_back(t1);
    mesh.indices.push_back(b1);

    mesh.indices.push_back(t0);
    mesh.indices.push_back(b1);
    mesh.indices.push_back(b0);
  }

  /* Top cap (+Y). */
  const u32 top_center = static_cast<u32>(mesh.vertices.size());
  mesh.vertices.push_back(
      MakeVertex(0.0f, half_h, 0.0f, 0.0f, 1.0f, 0.0f, 0.5f, 0.5f, 1.0f, 0.0f, 0.0f, 1.0f));
  const u32 top_ring = static_cast<u32>(mesh.vertices.size());
  for (u32 s = 0u; s <= sl; ++s) {
    const f32 theta = (static_cast<f32>(s) / static_cast<f32>(sl)) * kTwoPi;
    const f32 cos_t = std::cos(theta);
    const f32 sin_t = std::sin(theta);
    const f32 u = 0.5f + 0.5f * cos_t;
    const f32 v = 0.5f + 0.5f * sin_t;

    mesh.vertices.push_back(
        MakeVertex(r * cos_t, half_h, r * sin_t, 0.0f, 1.0f, 0.0f, u, v, 1.0f, 0.0f, 0.0f, 1.0f));
  }
  for (u32 s = 0u; s < sl; ++s) {
    mesh.indices.push_back(top_center);
    mesh.indices.push_back(top_ring + s + 1u);
    mesh.indices.push_back(top_ring + s);
  }

  /* Bottom cap (-Y). */
  const u32 bot_center = static_cast<u32>(mesh.vertices.size());
  mesh.vertices.push_back(
      MakeVertex(0.0f, -half_h, 0.0f, 0.0f, -1.0f, 0.0f, 0.5f, 0.5f, 1.0f, 0.0f, 0.0f, 1.0f));
  const u32 bot_ring = static_cast<u32>(mesh.vertices.size());
  for (u32 s = 0u; s <= sl; ++s) {
    const f32 theta = (static_cast<f32>(s) / static_cast<f32>(sl)) * kTwoPi;
    const f32 cos_t = std::cos(theta);
    const f32 sin_t = std::sin(theta);
    const f32 u = 0.5f + 0.5f * cos_t;
    const f32 v = 0.5f - 0.5f * sin_t;

    mesh.vertices.push_back(
        MakeVertex(r * cos_t, -half_h, r * sin_t, 0.0f, -1.0f, 0.0f, u, v, 1.0f, 0.0f, 0.0f, 1.0f));
  }
  for (u32 s = 0u; s < sl; ++s) {
    mesh.indices.push_back(bot_center);
    mesh.indices.push_back(bot_ring + s);
    mesh.indices.push_back(bot_ring + s + 1u);
  }

  FinalizeSingleSubMesh(mesh, "Cylinder");
  return mesh;
}

} /* namespace mosaic::assets */

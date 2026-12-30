#include <doctest.h>

#include <array>
#include <cmath>
#include <limits>
#include <span>
#include <vector>

#include <mosaic/assets/mesh_loader.hpp>
#include <mosaic/assets/procedural_mesh.hpp>
#include <mosaic/assets/texture_loader.hpp>
#include <mosaic/base/defines.hpp>

namespace {

/* Valid 2x2 8-bit RGBA PNG:
 *   row 0: (255, 0, 0, 255), (0, 255, 0, 255)
 *   row 1: (0, 0, 255, 255), (255, 255, 255, 255) */
constexpr std::array<u8, 75> kValidPng2x2 = {
    0x89u, 0x50u, 0x4Eu, 0x47u, 0x0Du, 0x0Au, 0x1Au, 0x0Au, 0x00u, 0x00u, 0x00u, 0x0Du, 0x49u,
    0x48u, 0x44u, 0x52u, 0x00u, 0x00u, 0x00u, 0x02u, 0x00u, 0x00u, 0x00u, 0x02u, 0x08u, 0x06u,
    0x00u, 0x00u, 0x00u, 0x72u, 0xB6u, 0x0Du, 0x24u, 0x00u, 0x00u, 0x00u, 0x12u, 0x49u, 0x44u,
    0x41u, 0x54u, 0x78u, 0xDAu, 0x63u, 0xF8u, 0xCFu, 0xC0u, 0xF0u, 0x1Fu, 0x0Cu, 0x81u, 0x34u,
    0x18u, 0x00u, 0x00u, 0x49u, 0xC8u, 0x09u, 0xF7u, 0x03u, 0xD9u, 0x64u, 0xF1u, 0x00u, 0x00u,
    0x00u, 0x00u, 0x49u, 0x45u, 0x4Eu, 0x44u, 0xAEu, 0x42u, 0x60u, 0x82u,
};

constexpr std::array<u8, 12> kInvalidBytes = {
    0xDEu, 0xADu, 0xBEu, 0xEFu, 0x00u, 0x11u, 0x22u, 0x33u, 0x44u, 0x55u, 0x66u, 0x77u,
};

void AppendLe32(std::vector<u8> &out, u32 v) {
  out.push_back(static_cast<u8>(v & 0xFFu));
  out.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

void WriteLe32At(std::vector<u8> &out, std::size_t offset, u32 v) {
  out[offset + 0u] = static_cast<u8>(v & 0xFFu);
  out[offset + 1u] = static_cast<u8>((v >> 8u) & 0xFFu);
  out[offset + 2u] = static_cast<u8>((v >> 16u) & 0xFFu);
  out[offset + 3u] = static_cast<u8>((v >> 24u) & 0xFFu);
}

void AppendLe64(std::vector<u8> &out, u64 v) {
  AppendLe32(out, static_cast<u32>(v & 0xFFFFFFFFull));
  AppendLe32(out, static_cast<u32>((v >> 32u) & 0xFFFFFFFFull));
}

constexpr u32 MakeFourCc(char a, char b, char c, char d) noexcept {
  return static_cast<u32>(static_cast<u8>(a)) | (static_cast<u32>(static_cast<u8>(b)) << 8u) |
         (static_cast<u32>(static_cast<u8>(c)) << 16u) |
         (static_cast<u32>(static_cast<u8>(d)) << 24u);
}

std::vector<u8> MakeSyntheticKtx2(u32 vk_format, u32 width, u32 height,
                                  const std::vector<std::vector<u8>> &mip_payloads,
                                  u32 supercompression = 0u) {
  constexpr std::array<u8, 12> kMagic = {
      0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u, 0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
  };
  std::vector<u8> buf;
  buf.insert(buf.end(), kMagic.begin(), kMagic.end());
  AppendLe32(buf, vk_format);
  AppendLe32(buf, 1u); /* typeSize */
  AppendLe32(buf, width);
  AppendLe32(buf, height);
  AppendLe32(buf, 0u); /* pixelDepth */
  AppendLe32(buf, 0u); /* layerCount */
  AppendLe32(buf, 1u); /* faceCount */
  AppendLe32(buf, static_cast<u32>(mip_payloads.size()));
  AppendLe32(buf, supercompression);
  /* Basic Data Format Descriptor with one sample; the reader checks model, transfer function,
   * block extent and bytes per block against vkFormat. */
  u32 model = 1u;
  u32 extent = 4u;
  u32 block_bytes = 16u;
  switch (vk_format) {
  case 37u:
  case 50u:
    extent = 1u;
    block_bytes = 4u;
    break;
  case 132u:
    model = 128u;
    block_bytes = 8u;
    break;
  case 137u:
    model = 130u;
    break;
  case 139u:
    model = 131u;
    block_bytes = 8u;
    break;
  default:
    model = 134u;
    break;
  }
  const u32 transfer = (vk_format == 50u || vk_format == 132u || vk_format == 146u) ? 2u : 1u;
  const u32 dfd_offset = 80u + static_cast<u32>(mip_payloads.size()) * 24u;
  constexpr u32 kDfdBytes = 44u;

  AppendLe32(buf, dfd_offset);
  AppendLe32(buf, kDfdBytes);
  AppendLe32(buf, 0u);   /* kvdByteOffset */
  AppendLe32(buf, 0u);   /* kvdByteLength */
  AppendLe64(buf, 0ull); /* sgdByteOffset */
  AppendLe64(buf, 0ull); /* sgdByteLength */

  /* Levels are stored smallest first, each aligned to its block size. */
  std::vector<u64> offsets(mip_payloads.size(), 0ull);
  u64 cursor = dfd_offset + kDfdBytes;
  for (std::size_t level = mip_payloads.size(); level-- > 0u;) {
    cursor = (cursor + block_bytes - 1u) / block_bytes * block_bytes;
    offsets[level] = cursor;
    cursor += mip_payloads[level].size();
  }
  for (std::size_t level = 0u; level < mip_payloads.size(); ++level) {
    AppendLe64(buf, offsets[level]);
    AppendLe64(buf, static_cast<u64>(mip_payloads[level].size()));
    AppendLe64(buf, static_cast<u64>(mip_payloads[level].size()));
  }

  AppendLe32(buf, kDfdBytes);
  AppendLe32(buf, 0u);
  AppendLe32(buf, 2u | (40u << 16u));
  AppendLe32(buf, model | (1u << 8u) | (transfer << 16u));
  AppendLe32(buf, (extent - 1u) | ((extent - 1u) << 8u));
  AppendLe32(buf, block_bytes);
  AppendLe32(buf, 0u);
  AppendLe32(buf, (block_bytes * 8u - 1u) << 16u);
  AppendLe32(buf, 0u);
  AppendLe32(buf, 0u);
  AppendLe32(buf, 0xFFFFFFFFu);

  for (std::size_t level = mip_payloads.size(); level-- > 0u;) {
    buf.resize(static_cast<std::size_t>(offsets[level]), 0u);
    buf.insert(buf.end(), mip_payloads[level].begin(), mip_payloads[level].end());
  }
  return buf;
}

std::vector<u8> MakeSyntheticDdsFourCc(u32 fourcc, u32 width, u32 height,
                                       const std::vector<std::vector<u8>> &mip_payloads) {
  std::vector<u8> buf(128u, 0u);
  WriteLe32At(buf, 0u, 0x20534444u);                            /* "DDS " */
  WriteLe32At(buf, 4u, 124u);                                   /* dwSize */
  WriteLe32At(buf, 8u, 0x00021007u);                            /* flags */
  WriteLe32At(buf, 12u, height);                                /* dwHeight */
  WriteLe32At(buf, 16u, width);                                 /* dwWidth */
  WriteLe32At(buf, 28u, static_cast<u32>(mip_payloads.size())); /* dwMipMapCount */
  WriteLe32At(buf, 76u, 32u);                                   /* ddspf.dwSize */
  WriteLe32At(buf, 80u, 0x4u);                                  /* DDPF_FOURCC */
  WriteLe32At(buf, 84u, fourcc);                                /* dwFourCC */
  WriteLe32At(buf, 108u, 0x00401008u);                          /* dwCaps */
  for (const auto &mip : mip_payloads) {
    buf.insert(buf.end(), mip.begin(), mip.end());
  }
  return buf;
}

std::vector<u8> MakeSyntheticDdsDx10(u32 dxgi_format, u32 width, u32 height, u32 mip_count,
                                     u32 array_size, const std::vector<u8> &payload,
                                     u32 resource_dim = 3u, u32 misc_flag = 0u) {
  std::vector<u8> buf(148u, 0u);
  WriteLe32At(buf, 0u, 0x20534444u); /* "DDS " */
  WriteLe32At(buf, 4u, 124u);        /* dwSize */
  WriteLe32At(buf, 8u, 0x00021007u); /* flags */
  WriteLe32At(buf, 12u, height);     /* dwHeight */
  WriteLe32At(buf, 16u, width);      /* dwWidth */
  WriteLe32At(buf, 28u, mip_count);  /* dwMipMapCount */
  WriteLe32At(buf, 76u, 32u);        /* ddspf.dwSize */
  WriteLe32At(buf, 80u, 0x4u);       /* DDPF_FOURCC */
  WriteLe32At(buf, 84u, MakeFourCc('D', 'X', '1', '0'));
  WriteLe32At(buf, 108u, 0x00401008u);  /* dwCaps */
  WriteLe32At(buf, 128u, dxgi_format);  /* dxgiFormat */
  WriteLe32At(buf, 132u, resource_dim); /* resourceDimension */
  WriteLe32At(buf, 136u, misc_flag);    /* miscFlag */
  WriteLe32At(buf, 140u, array_size);   /* arraySize */
  buf.insert(buf.end(), payload.begin(), payload.end());
  return buf;
}

std::vector<u8> MakeSyntheticDdsUncompressed32(u32 width, u32 height, u32 r_mask, u32 g_mask,
                                               u32 b_mask, u32 a_mask,
                                               const std::vector<std::vector<u8>> &mip_payloads) {
  std::vector<u8> buf(128u, 0u);
  WriteLe32At(buf, 0u, 0x20534444u);
  WriteLe32At(buf, 4u, 124u);
  WriteLe32At(buf, 8u, 0x00021007u);
  WriteLe32At(buf, 12u, height);
  WriteLe32At(buf, 16u, width);
  WriteLe32At(buf, 28u, static_cast<u32>(mip_payloads.size()));
  WriteLe32At(buf, 76u, 32u);
  WriteLe32At(buf, 80u, 0x41u); /* DDPF_RGB | DDPF_ALPHAPIXELS */
  WriteLe32At(buf, 88u, 32u);   /* dwRGBBitCount */
  WriteLe32At(buf, 92u, r_mask);
  WriteLe32At(buf, 96u, g_mask);
  WriteLe32At(buf, 100u, b_mask);
  WriteLe32At(buf, 104u, a_mask);
  for (const auto &mip : mip_payloads) {
    buf.insert(buf.end(), mip.begin(), mip.end());
  }
  return buf;
}

} /* namespace */

TEST_SUITE("LoadersAndCook") {

  TEST_CASE("DecodeImageFromMemory decodes 2x2 PNG and builds 2-level mip "
            "chain") {
    const auto decoded = mosaic::assets::DecodeImageFromMemory(
        std::span<const u8>(kValidPng2x2.data(), kValidPng2x2.size()), false);
    REQUIRE(decoded.has_value());
    CHECK(decoded->width == 2u);
    CHECK(decoded->height == 2u);
    CHECK(decoded->channels == 4u);
    REQUIRE(decoded->pixels.size() == 16u);

    /* Top-left pixel is opaque red (255, 0, 0, 255). */
    CHECK(decoded->pixels[0] == 255u);
    CHECK(decoded->pixels[1] == 0u);
    CHECK(decoded->pixels[2] == 0u);
    CHECK(decoded->pixels[3] == 255u);

    const auto mips = mosaic::assets::GenerateMipChainRgba8(*decoded);
    REQUIRE(mips.size() == 2u);

    CHECK(mips[0].width == 2u);
    CHECK(mips[0].height == 2u);
    CHECK(mips[0].pixels.size() == 16u);

    CHECK(mips[1].width == 1u);
    CHECK(mips[1].height == 1u);
    REQUIRE(mips[1].pixels.size() == 4u);
    CHECK(mips[1].pixels[3] == 255u);
  }

  TEST_CASE("GenerateMipChainRgba8 performs gamma-correct linear sRGB averaging vs linear mode") {
    /* 2x2 black/white checkerboard: linear average is 0.5, which is ~188 in sRGB
       vs 128 when averaging raw encoded bytes linearly. */
    mosaic::assets::DecodedImage checker{};
    checker.width = 2u;
    checker.height = 2u;
    checker.channels = 4u;
    checker.pixels = {
        0u, 0u, 0u, 255u, 255u, 255u, 255u, 128u, 255u, 255u, 255u, 128u, 0u, 0u, 0u, 255u,
    };

    const auto srgb_mips = mosaic::assets::GenerateMipChainRgba8(checker, true);
    REQUIRE(srgb_mips.size() == 2u);
    CHECK(srgb_mips[1].pixels[0] >= 186u);
    CHECK(srgb_mips[1].pixels[0] <= 189u);
    CHECK(srgb_mips[1].pixels[1] == srgb_mips[1].pixels[0]);
    CHECK(srgb_mips[1].pixels[2] == srgb_mips[1].pixels[0]);
    /* Alpha stays linear: (255 + 128 + 128 + 255 + 2) / 4 = 192. */
    CHECK(srgb_mips[1].pixels[3] == 192u);

    const auto linear_mips = mosaic::assets::GenerateMipChainRgba8(checker, false);
    REQUIRE(linear_mips.size() == 2u);
    CHECK(linear_mips[1].pixels[0] == 128u);
    CHECK(linear_mips[1].pixels[3] == 192u);
  }

  TEST_CASE("DecodeKtx2FromMemory decodes BC7/BC5/BC4/BC3/BC1/RGBA8/BGRA8 with mip levels and "
            "rejects invalid containers") {
    /* 8x8 BC7_SRGB (VkFormat 146) with 2 mip levels: 8x8 (4 blocks = 64B) and 4x4 (1 block = 16B).
     */
    std::vector<u8> mip0(64u, 0xA5u);
    std::vector<u8> mip1(16u, 0x5Au);
    const auto ktx2_bc7 = MakeSyntheticKtx2(146u, 8u, 8u, {mip0, mip1});

    const auto decoded = mosaic::assets::DecodeKtx2FromMemory(ktx2_bc7);
    REQUIRE(decoded.has_value());
    CHECK(decoded->width == 8u);
    CHECK(decoded->height == 8u);
    CHECK(decoded->layers == 1u);
    CHECK(decoded->faces == 1u);
    CHECK(decoded->format == mosaic::assets::TextureFormat::Bc7Srgb);
    CHECK(mosaic::assets::IsBlockCompressedFormat(decoded->format));
    REQUIRE(decoded->mips.size() == 2u);
    CHECK(decoded->mips[0].width == 8u);
    CHECK(decoded->mips[0].height == 8u);
    CHECK(decoded->mips[0].data == mip0);
    CHECK(decoded->mips[1].width == 4u);
    CHECK(decoded->mips[1].height == 4u);
    CHECK(decoded->mips[1].data == mip1);

    /* 4x4 BC1_SRGB (VkFormat 132): 1 block = 8 bytes. */
    const auto ktx2_bc1 = MakeSyntheticKtx2(132u, 4u, 4u, {std::vector<u8>(8u, 0x11u)});
    const auto dec_bc1 = mosaic::assets::DecodeKtx2FromMemory(ktx2_bc1);
    REQUIRE(dec_bc1.has_value());
    CHECK(dec_bc1->format == mosaic::assets::TextureFormat::Bc1Srgb);
    CHECK(mosaic::assets::IsBlockCompressedFormat(dec_bc1->format));

    /* 4x4 BC3_UNORM (VkFormat 137): 1 block = 16 bytes. */
    const auto ktx2_bc3 = MakeSyntheticKtx2(137u, 4u, 4u, {std::vector<u8>(16u, 0x22u)});
    const auto dec_bc3 = mosaic::assets::DecodeKtx2FromMemory(ktx2_bc3);
    REQUIRE(dec_bc3.has_value());
    CHECK(dec_bc3->format == mosaic::assets::TextureFormat::Bc3Unorm);

    /* 4x4 BC4_UNORM (VkFormat 139): 1 block = 8 bytes. */
    const auto ktx2_bc4 = MakeSyntheticKtx2(139u, 4u, 4u, {std::vector<u8>(8u, 0x33u)});
    const auto dec_bc4 = mosaic::assets::DecodeKtx2FromMemory(ktx2_bc4);
    REQUIRE(dec_bc4.has_value());
    CHECK(dec_bc4->format == mosaic::assets::TextureFormat::Bc4Unorm);
    CHECK(dec_bc4->mips[0].data.size() == 8u);

    /* 2x2 RGBA8_UNORM (VkFormat 37): 16 bytes. */
    const auto ktx2_rgba = MakeSyntheticKtx2(37u, 2u, 2u, {std::vector<u8>(16u, 0x7Fu)});
    const auto dec_rgba = mosaic::assets::DecodeKtx2FromMemory(ktx2_rgba);
    REQUIRE(dec_rgba.has_value());
    CHECK(dec_rgba->format == mosaic::assets::TextureFormat::Rgba8Unorm);
    CHECK_FALSE(mosaic::assets::IsBlockCompressedFormat(dec_rgba->format));

    /* 2x2 BGRA8_SRGB (VkFormat 50): 16 bytes. */
    const auto ktx2_bgra = MakeSyntheticKtx2(50u, 2u, 2u, {std::vector<u8>(16u, 0x44u)});
    const auto dec_bgra = mosaic::assets::DecodeKtx2FromMemory(ktx2_bgra);
    REQUIRE(dec_bgra.has_value());
    CHECK(dec_bgra->format == mosaic::assets::TextureFormat::Bgra8Srgb);

    /* Unsupported supercompression (Zstd = 2) is rejected cleanly. */
    const auto ktx2_zstd = MakeSyntheticKtx2(146u, 4u, 4u, {std::vector<u8>(16u, 0u)}, 2u);
    const auto err_zstd = mosaic::assets::DecodeKtx2FromMemory(ktx2_zstd);
    CHECK_FALSE(err_zstd.has_value());
    CHECK(err_zstd.error().category == mosaic::ErrorCategory::UnsupportedFormat);

    /* Unsupported VkFormat is rejected cleanly. */
    const auto ktx2_bad_fmt = MakeSyntheticKtx2(9999u, 4u, 4u, {std::vector<u8>(16u, 0u)});
    const auto err_fmt = mosaic::assets::DecodeKtx2FromMemory(ktx2_bad_fmt);
    CHECK_FALSE(err_fmt.has_value());
    CHECK(err_fmt.error().category == mosaic::ErrorCategory::UnsupportedFormat);

    /* Truncated / corrupt inputs are rejected. */
    CHECK_FALSE(mosaic::assets::DecodeKtx2FromMemory(kInvalidBytes).has_value());
    CHECK_FALSE(mosaic::assets::DecodeKtx2FromMemory(std::span<const u8>{}).has_value());
  }

  TEST_CASE("DecodeDdsFromMemory decodes BC1/BC3/BC4/BC5/BC7/RGBA8/BGRA8 and mip chains") {
    /* DX9 DXT1 (BC1) 8x8 with full 4-level mip chain: 32B + 8B + 8B + 8B. */
    std::vector<u8> dxt1_m0(32u, 0x10u);
    std::vector<u8> dxt1_m1(8u, 0x20u);
    std::vector<u8> dxt1_m2(8u, 0x30u);
    std::vector<u8> dxt1_m3(8u, 0x40u);
    const auto dds_dxt1 = MakeSyntheticDdsFourCc(MakeFourCc('D', 'X', 'T', '1'), 8u, 8u,
                                                 {dxt1_m0, dxt1_m1, dxt1_m2, dxt1_m3});
    const auto dec_bc1_srgb = mosaic::assets::DecodeDdsFromMemory(dds_dxt1, true);
    REQUIRE(dec_bc1_srgb.has_value());
    CHECK(dec_bc1_srgb->format == mosaic::assets::TextureFormat::Bc1Srgb);
    CHECK(dec_bc1_srgb->width == 8u);
    CHECK(dec_bc1_srgb->height == 8u);
    REQUIRE(dec_bc1_srgb->mips.size() == 4u);
    CHECK(dec_bc1_srgb->mips[0].data == dxt1_m0);
    CHECK(dec_bc1_srgb->mips[1].data == dxt1_m1);
    CHECK(dec_bc1_srgb->mips[2].width == 2u);
    CHECK(dec_bc1_srgb->mips[2].data == dxt1_m2);
    CHECK(dec_bc1_srgb->mips[3].width == 1u);
    CHECK(dec_bc1_srgb->mips[3].data == dxt1_m3);

    const auto dec_bc1_lin = mosaic::assets::DecodeDdsFromMemory(dds_dxt1, false);
    REQUIRE(dec_bc1_lin.has_value());
    CHECK(dec_bc1_lin->format == mosaic::assets::TextureFormat::Bc1Unorm);

    /* DX9 DXT5 (BC3) 4x4: 16 bytes. */
    const auto dds_dxt5 = MakeSyntheticDdsFourCc(MakeFourCc('D', 'X', 'T', '5'), 4u, 4u,
                                                 {std::vector<u8>(16u, 0x35u)});
    const auto dec_bc3 = mosaic::assets::DecodeDdsFromMemory(dds_dxt5, true);
    REQUIRE(dec_bc3.has_value());
    CHECK(dec_bc3->format == mosaic::assets::TextureFormat::Bc3Srgb);
    CHECK(dec_bc3->mips[0].data.size() == 16u);

    /* DX9 ATI1 / BC4U (BC4) 4x4: 8 bytes. */
    const auto dds_ati1 = MakeSyntheticDdsFourCc(MakeFourCc('A', 'T', 'I', '1'), 4u, 4u,
                                                 {std::vector<u8>(8u, 0x41u)});
    const auto dec_bc4 = mosaic::assets::DecodeDdsFromMemory(dds_ati1, true);
    REQUIRE(dec_bc4.has_value());
    CHECK(dec_bc4->format == mosaic::assets::TextureFormat::Bc4Unorm);

    const auto dds_bc4u = MakeSyntheticDdsFourCc(MakeFourCc('B', 'C', '4', 'U'), 4u, 4u,
                                                 {std::vector<u8>(8u, 0x42u)});
    REQUIRE(mosaic::assets::DecodeDdsFromMemory(dds_bc4u, false).has_value());

    /* DX9 ATI2 / BC5U (BC5) 4x4: 16 bytes. */
    const auto dds_ati2 = MakeSyntheticDdsFourCc(MakeFourCc('A', 'T', 'I', '2'), 4u, 4u,
                                                 {std::vector<u8>(16u, 0x51u)});
    const auto dec_bc5 = mosaic::assets::DecodeDdsFromMemory(dds_ati2, false);
    REQUIRE(dec_bc5.has_value());
    CHECK(dec_bc5->format == mosaic::assets::TextureFormat::Bc5Unorm);

    /* DX10 BC7_UNORM_SRGB (DXGI 99) 8x8 with 2 mips and 2 array layers. */
    std::vector<u8> bc7_payload;
    /* Slice 0: mip 0 (64B of 0xA1) + mip 1 (16B of 0xA2). */
    bc7_payload.insert(bc7_payload.end(), 64u, 0xA1u);
    bc7_payload.insert(bc7_payload.end(), 16u, 0xA2u);
    /* Slice 1: mip 0 (64B of 0xB1) + mip 1 (16B of 0xB2). */
    bc7_payload.insert(bc7_payload.end(), 64u, 0xB1u);
    bc7_payload.insert(bc7_payload.end(), 16u, 0xB2u);
    const auto dds_bc7_arr = MakeSyntheticDdsDx10(99u, 8u, 8u, 2u, 2u, bc7_payload);
    const auto dec_bc7 = mosaic::assets::DecodeDdsFromMemory(dds_bc7_arr, false);
    REQUIRE(dec_bc7.has_value());
    CHECK(dec_bc7->format == mosaic::assets::TextureFormat::Bc7Srgb);
    CHECK(dec_bc7->layers == 2u);
    CHECK(dec_bc7->faces == 1u);
    REQUIRE(dec_bc7->mips.size() == 2u);
    REQUIRE(dec_bc7->mips[0].data.size() == 128u);
    CHECK(dec_bc7->mips[0].data[0] == 0xA1u);
    CHECK(dec_bc7->mips[0].data[64] == 0xB1u);
    REQUIRE(dec_bc7->mips[1].data.size() == 32u);
    CHECK(dec_bc7->mips[1].data[0] == 0xA2u);
    CHECK(dec_bc7->mips[1].data[16] == 0xB2u);

    /* DX10 BC7_TYPELESS (DXGI 97) respects srgb_hint. */
    const auto dds_bc7_typeless =
        MakeSyntheticDdsDx10(97u, 4u, 4u, 1u, 1u, std::vector<u8>(16u, 7u));
    REQUIRE(mosaic::assets::DecodeDdsFromMemory(dds_bc7_typeless, true)->format ==
            mosaic::assets::TextureFormat::Bc7Srgb);
    REQUIRE(mosaic::assets::DecodeDdsFromMemory(dds_bc7_typeless, false)->format ==
            mosaic::assets::TextureFormat::Bc7Unorm);

    /* DX10 R8G8B8A8_UNORM (DXGI 28) & B8G8R8A8_UNORM_SRGB (DXGI 91). */
    const auto dds_rgba_dx10 =
        MakeSyntheticDdsDx10(28u, 2u, 2u, 1u, 1u, std::vector<u8>(16u, 0x99u));
    const auto dec_rgba_dx10 = mosaic::assets::DecodeDdsFromMemory(dds_rgba_dx10, true);
    REQUIRE(dec_rgba_dx10.has_value());
    CHECK(dec_rgba_dx10->format == mosaic::assets::TextureFormat::Rgba8Unorm);

    const auto dds_bgra_dx10 =
        MakeSyntheticDdsDx10(91u, 2u, 2u, 1u, 1u, std::vector<u8>(16u, 0x88u));
    const auto dec_bgra_dx10 = mosaic::assets::DecodeDdsFromMemory(dds_bgra_dx10, false);
    REQUIRE(dec_bgra_dx10.has_value());
    CHECK(dec_bgra_dx10->format == mosaic::assets::TextureFormat::Bgra8Srgb);

    /* DX9 uncompressed 32-bit RGBA8 and BGRA8. */
    const auto dds_rgba_dx9 = MakeSyntheticDdsUncompressed32(
        2u, 2u, 0x000000FFu, 0x0000FF00u, 0x00FF0000u, 0xFF000000u, {std::vector<u8>(16u, 0xCCu)});
    const auto dec_rgba_dx9 = mosaic::assets::DecodeDdsFromMemory(dds_rgba_dx9, true);
    REQUIRE(dec_rgba_dx9.has_value());
    CHECK(dec_rgba_dx9->format == mosaic::assets::TextureFormat::Rgba8Srgb);

    const auto dds_bgra_dx9 = MakeSyntheticDdsUncompressed32(
        2u, 2u, 0x00FF0000u, 0x0000FF00u, 0x000000FFu, 0xFF000000u, {std::vector<u8>(16u, 0xDDu)});
    const auto dec_bgra_dx9 = mosaic::assets::DecodeDdsFromMemory(dds_bgra_dx9, false);
    REQUIRE(dec_bgra_dx9.has_value());
    CHECK(dec_bgra_dx9->format == mosaic::assets::TextureFormat::Bgra8Unorm);
  }

  TEST_CASE("DecodeDdsFromMemory rejects malformed, truncated, and unsupported DDS inputs") {
    CHECK_FALSE(mosaic::assets::DecodeDdsFromMemory(std::span<const u8>{}).has_value());
    CHECK_FALSE(mosaic::assets::DecodeDdsFromMemory(kInvalidBytes).has_value());

    /* Truncated mip payload. */
    auto dds_trunc =
        MakeSyntheticDdsFourCc(MakeFourCc('D', 'X', 'T', '1'), 8u, 8u, {std::vector<u8>(31u, 0u)});
    CHECK_FALSE(mosaic::assets::DecodeDdsFromMemory(dds_trunc).has_value());

    /* Truncated DX10 extension header (128 bytes instead of 148). */
    auto dds_trunc_dx10 = MakeSyntheticDdsFourCc(MakeFourCc('D', 'X', '1', '0'), 4u, 4u, {});
    CHECK_FALSE(mosaic::assets::DecodeDdsFromMemory(dds_trunc_dx10).has_value());

    /* Excessive mipMapCount (> bit_width(max(w, h))). */
    auto dds_bad_mips =
        MakeSyntheticDdsFourCc(MakeFourCc('D', 'X', 'T', '1'), 4u, 4u, {std::vector<u8>(64u, 0u)});
    WriteLe32At(dds_bad_mips, 28u, 20u);
    CHECK_FALSE(mosaic::assets::DecodeDdsFromMemory(dds_bad_mips).has_value());

    /* Unsupported DXGI format. */
    const auto dds_bad_dxgi = MakeSyntheticDdsDx10(999u, 4u, 4u, 1u, 1u, std::vector<u8>(16u, 0u));
    const auto err_dxgi = mosaic::assets::DecodeDdsFromMemory(dds_bad_dxgi);
    CHECK_FALSE(err_dxgi.has_value());
    CHECK(err_dxgi.error().category == mosaic::ErrorCategory::UnsupportedFormat);

    /* 3D DX10 texture rejected. */
    const auto dds_3d = MakeSyntheticDdsDx10(98u, 4u, 4u, 1u, 1u, std::vector<u8>(16u, 0u), 4u);
    CHECK_FALSE(mosaic::assets::DecodeDdsFromMemory(dds_3d).has_value());
  }

  TEST_CASE("DecodeTextureFromMemory auto-dispatches KTX2, DDS, and PNG by magic bytes") {
    const auto ktx2 = MakeSyntheticKtx2(146u, 4u, 4u, {std::vector<u8>(16u, 0x11u)});
    const auto dds = MakeSyntheticDdsDx10(98u, 4u, 4u, 1u, 1u, std::vector<u8>(16u, 0x22u));

    const auto r_ktx2 = mosaic::assets::DecodeTextureFromMemory(ktx2);
    REQUIRE(r_ktx2.has_value());
    CHECK(r_ktx2->format == mosaic::assets::TextureFormat::Bc7Srgb);

    const auto r_dds = mosaic::assets::DecodeTextureFromMemory(dds);
    REQUIRE(r_dds.has_value());
    CHECK(r_dds->format == mosaic::assets::TextureFormat::Bc7Unorm);

    const auto r_png = mosaic::assets::DecodeTextureFromMemory(kValidPng2x2, true, false);
    REQUIRE(r_png.has_value());
    CHECK(r_png->format == mosaic::assets::TextureFormat::Rgba8Srgb);
    CHECK(r_png->width == 2u);
    CHECK(r_png->height == 2u);
    REQUIRE(r_png->mips.size() == 1u);
    CHECK(r_png->mips[0].data.size() == 16u);
    CHECK(r_png->mips[0].data[0] == 255u);

    CHECK_FALSE(mosaic::assets::DecodeTextureFromMemory(std::span<const u8>{}).has_value());
    CHECK_FALSE(mosaic::assets::DecodeTextureFromMemory(kInvalidBytes).has_value());
  }

  TEST_CASE("DecodeImageFromMemory rejects empty and corrupt byte buffers") {
    const auto empty_res = mosaic::assets::DecodeImageFromMemory(std::span<const u8>{}, false);
    CHECK_FALSE(empty_res.has_value());
    CHECK_FALSE(empty_res.error().message.empty());

    const auto bad_res = mosaic::assets::DecodeImageFromMemory(
        std::span<const u8>(kInvalidBytes.data(), kInvalidBytes.size()), false);
    CHECK_FALSE(bad_res.has_value());
    CHECK_FALSE(bad_res.error().message.empty());

    const mosaic::assets::DecodedImage invalid_img{};
    CHECK(mosaic::assets::GenerateMipChainRgba8(invalid_img).empty());
  }

  TEST_CASE("LoadMeshFromMemory rejects empty and invalid mesh byte buffers") {
    const auto empty_res = mosaic::assets::LoadMeshFromMemory(std::span<const u8>{}, "glb");
    CHECK_FALSE(empty_res.has_value());
    CHECK_FALSE(empty_res.error().message.empty());

    const auto bad_res = mosaic::assets::LoadMeshFromMemory(
        std::span<const u8>(kInvalidBytes.data(), kInvalidBytes.size()), "glb");
    CHECK_FALSE(bad_res.has_value());
    CHECK_FALSE(bad_res.error().message.empty());
  }

  TEST_CASE("GenerateMipChainRgba8 rejects overflow and excessive dimensions") {
    mosaic::assets::DecodedImage img{};
    img.channels = 4u;
    img.pixels.assign(64u, 255u);

    img.width = 0x10000u;
    img.height = 0x10000u;
    CHECK(mosaic::assets::GenerateMipChainRgba8(img, false).empty());

    img.width = U32_MAX;
    img.height = 2u;
    CHECK(mosaic::assets::GenerateMipChainRgba8(img, true).empty());

    img.width = mosaic::assets::kMaxImageDimension + 1u;
    img.height = 1u;
    CHECK(mosaic::assets::GenerateMipChainRgba8(img, false).empty());
  }

  TEST_CASE("Procedural mesh builders clamp U32_MAX subdivisions and reject non-finite sizes") {
    const f32 nan_val = std::numeric_limits<f32>::quiet_NaN();
    const f32 inf_val = std::numeric_limits<f32>::infinity();

    const auto box = mosaic::assets::MakeBoxMesh(nan_val, inf_val, -inf_val);
    REQUIRE_FALSE(box.vertices.empty());
    for (const auto &v : box.vertices) {
      CHECK(std::isfinite(v.px));
      CHECK(std::isfinite(v.py));
      CHECK(std::isfinite(v.pz));
    }

    const auto plane = mosaic::assets::MakePlaneMesh(nan_val, inf_val, 0u, 0u);
    REQUIRE_FALSE(plane.vertices.empty());
    CHECK(std::isfinite(plane.vertices.front().px));

    const auto sphere = mosaic::assets::MakeSphereMesh(inf_val, 0u, 0u);
    REQUIRE_FALSE(sphere.vertices.empty());
    CHECK(std::isfinite(sphere.vertices.front().px));

    const auto cyl = mosaic::assets::MakeCylinderMesh(nan_val, inf_val, U32_MAX);
    REQUIRE_FALSE(cyl.vertices.empty());
    CHECK(cyl.vertices.size() <= 4097u * 4u + 2u);
    CHECK(std::isfinite(cyl.vertices.front().px));
    CHECK(std::isfinite(cyl.vertices.front().py));
  }

} /* TEST_SUITE("LoadersAndCook") */

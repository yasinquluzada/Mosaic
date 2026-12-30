#include "ktx2_writer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <string_view>

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#pragma clang diagnostic ignored "-Wsign-conversion"
#pragma clang diagnostic ignored "-Wconversion"
#pragma clang diagnostic ignored "-Wmissing-field-initializers"
#elif defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wconversion"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#elif defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4244 4267 4456 4505)
#endif

#include <bc_compress.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace mosaic::cook {

namespace {

constexpr std::array<u8, 12> kIdentifier = {
    0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u, 0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
};
constexpr u64 kHeaderBytes = 80u;
constexpr u64 kLevelEntryBytes = 24u;

/* Khronos Data Format Specification 1.3 values. */
constexpr u32 kDfdVersion = 2u;
constexpr u32 kDfdPrimariesBt709 = 1u;
constexpr u32 kDfdTransferLinear = 1u;
constexpr u32 kDfdTransferSrgb = 2u;
constexpr u32 kDfdModelBc4 = 131u;
constexpr u32 kDfdModelBc5 = 132u;
constexpr u32 kDfdModelBc7 = 134u;

constexpr std::string_view kWriterKey = "KTXwriter";
constexpr std::string_view kWriterValue = "mosaic-cook";

struct FormatInfo {
  u32 color_model;
  u32 transfer;
  u32 block_bytes;
  /* BC5 describes its red and green halves separately; the others have one sample. */
  u32 sample_count;
};

[[nodiscard]] bool LookupFormat(Ktx2Format format, FormatInfo &out) noexcept {
  switch (format) {
  case Ktx2Format::Bc4Unorm:
    out = {kDfdModelBc4, kDfdTransferLinear, 8u, 1u};
    return true;
  case Ktx2Format::Bc5Unorm:
    out = {kDfdModelBc5, kDfdTransferLinear, 16u, 2u};
    return true;
  case Ktx2Format::Bc7Unorm:
    out = {kDfdModelBc7, kDfdTransferLinear, 16u, 1u};
    return true;
  case Ktx2Format::Bc7Srgb:
    out = {kDfdModelBc7, kDfdTransferSrgb, 16u, 1u};
    return true;
  }
  return false;
}

void AppendLe32(std::vector<u8> &out, u32 v) {
  out.push_back(static_cast<u8>(v & 0xFFu));
  out.push_back(static_cast<u8>((v >> 8u) & 0xFFu));
  out.push_back(static_cast<u8>((v >> 16u) & 0xFFu));
  out.push_back(static_cast<u8>((v >> 24u) & 0xFFu));
}

void AppendLe64(std::vector<u8> &out, u64 v) {
  AppendLe32(out, static_cast<u32>(v & 0xFFFFFFFFull));
  AppendLe32(out, static_cast<u32>(v >> 32u));
}

void AppendDfd(std::vector<u8> &out, const FormatInfo &info) {
  const u32 block_size = 24u + 16u * info.sample_count;
  AppendLe32(out, 4u + block_size); /* dfdTotalSize */
  AppendLe32(out, 0u);              /* vendorId = Khronos, descriptorType = basic */
  AppendLe32(out, kDfdVersion | (block_size << 16u));
  AppendLe32(out, info.color_model | (kDfdPrimariesBt709 << 8u) | (info.transfer << 16u));
  AppendLe32(out, 3u | (3u << 8u));  /* texel block 4x4x1x1, stored as extent - 1 */
  AppendLe32(out, info.block_bytes); /* bytesPlane0 */
  AppendLe32(out, 0u);               /* bytesPlane4..7 */

  const u32 sample_bits = info.block_bytes * 8u / info.sample_count;
  for (u32 s = 0u; s < info.sample_count; ++s) {
    /* bitOffset, bitLength - 1, channelType (color/red = 0, green = 1) */
    AppendLe32(out, (s * sample_bits) | ((sample_bits - 1u) << 16u) | (s << 24u));
    AppendLe32(out, 0u);          /* samplePosition */
    AppendLe32(out, 0u);          /* sampleLower */
    AppendLe32(out, 0xFFFFFFFFu); /* sampleUpper */
  }
}

void AppendWriterKvd(std::vector<u8> &out) {
  AppendLe32(out, static_cast<u32>(kWriterKey.size() + kWriterValue.size() + 2u));
  out.insert(out.end(), kWriterKey.begin(), kWriterKey.end());
  out.push_back(0u);
  out.insert(out.end(), kWriterValue.begin(), kWriterValue.end());
  out.push_back(0u);
  while (out.size() % 4u != 0u) {
    out.push_back(0u);
  }
}

} /* namespace */

Result<std::vector<u8>> EncodeKtx2(Ktx2Format format, u32 width, u32 height,
                                   std::span<const std::vector<u8>> levels) {
  FormatInfo info{};
  if (!LookupFormat(format, info)) {
    return std::unexpected(
        Error{ErrorCategory::UnsupportedFormat, "EncodeKtx2: unsupported format"});
  }
  if (width == 0u || height == 0u || width > assets::kMaxImageDimension ||
      height > assets::kMaxImageDimension || levels.empty() ||
      levels.size() > static_cast<std::size_t>(std::bit_width(std::max(width, height)))) {
    return std::unexpected(
        Error{ErrorCategory::InvalidArgument, "EncodeKtx2: invalid extent or level count"});
  }
  for (std::size_t level = 0u; level < levels.size(); ++level) {
    const u64 blocks_x = (std::max(1u, width >> level) + 3u) / 4u;
    const u64 blocks_y = (std::max(1u, height >> level) + 3u) / 4u;
    if (levels[level].size() != blocks_x * blocks_y * info.block_bytes) {
      return std::unexpected(Error{ErrorCategory::InvalidArgument,
                                   "EncodeKtx2: level payload does not match its extent"});
    }
  }

  std::vector<u8> dfd;
  AppendDfd(dfd, info);
  std::vector<u8> kvd;
  AppendWriterKvd(kvd);

  const u64 dfd_offset = kHeaderBytes + levels.size() * kLevelEntryBytes;
  const u64 kvd_offset = dfd_offset + dfd.size();

  /* Every block size here is a multiple of 4, so it is also the required level alignment. */
  std::vector<u64> offsets(levels.size(), 0u);
  u64 cursor = kvd_offset + kvd.size();
  for (std::size_t level = levels.size(); level-- > 0u;) {
    cursor = (cursor + info.block_bytes - 1u) / info.block_bytes * info.block_bytes;
    offsets[level] = cursor;
    cursor += levels[level].size();
  }

  std::vector<u8> out;
  out.reserve(static_cast<std::size_t>(cursor));
  out.insert(out.end(), kIdentifier.begin(), kIdentifier.end());
  AppendLe32(out, static_cast<u32>(format));
  AppendLe32(out, 1u); /* typeSize of a block-compressed format */
  AppendLe32(out, width);
  AppendLe32(out, height);
  AppendLe32(out, 0u); /* pixelDepth */
  AppendLe32(out, 0u); /* layerCount */
  AppendLe32(out, 1u); /* faceCount */
  AppendLe32(out, static_cast<u32>(levels.size()));
  AppendLe32(out, 0u); /* supercompressionScheme */
  AppendLe32(out, static_cast<u32>(dfd_offset));
  AppendLe32(out, static_cast<u32>(dfd.size()));
  AppendLe32(out, static_cast<u32>(kvd_offset));
  AppendLe32(out, static_cast<u32>(kvd.size()));
  AppendLe64(out, 0u); /* sgdByteOffset */
  AppendLe64(out, 0u); /* sgdByteLength */

  for (std::size_t level = 0u; level < levels.size(); ++level) {
    AppendLe64(out, offsets[level]);
    AppendLe64(out, levels[level].size());
    AppendLe64(out, levels[level].size());
  }
  out.insert(out.end(), dfd.begin(), dfd.end());
  out.insert(out.end(), kvd.begin(), kvd.end());
  for (std::size_t level = levels.size(); level-- > 0u;) {
    out.resize(static_cast<std::size_t>(offsets[level]), 0u);
    out.insert(out.end(), levels[level].begin(), levels[level].end());
  }
  return out;
}

Result<CookedTexture> CookKtx2(const assets::DecodedImage &image, Ktx2Format format, bool mipmaps) {
  FormatInfo info{};
  if (!LookupFormat(format, info)) {
    return std::unexpected(Error{ErrorCategory::UnsupportedFormat, "CookKtx2: unsupported format"});
  }
  if (image.width == 0u || image.height == 0u || image.width > assets::kMaxImageDimension ||
      image.height > assets::kMaxImageDimension || image.channels != 4u) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "CookKtx2: invalid RGBA8 image"});
  }
  const u64 pixel_count = static_cast<u64>(image.width) * static_cast<u64>(image.height);
  if (pixel_count > assets::kMaxImagePixels || image.pixels.size() < pixel_count * 4ull) {
    return std::unexpected(Error{ErrorCategory::InvalidArgument, "CookKtx2: invalid RGBA8 image"});
  }

  std::vector<assets::MipLevel> chain;
  if (mipmaps) {
    chain = assets::GenerateMipChainRgba8(image, info.transfer == kDfdTransferSrgb);
    if (chain.empty()) {
      return std::unexpected(
          Error{ErrorCategory::InvalidArgument, "CookKtx2: failed to generate mip chain"});
    }
  } else {
    chain.push_back({image.width, image.height, image.pixels});
  }

  CookedTexture cooked;
  std::vector<std::vector<u8>> levels;
  levels.reserve(chain.size());
  const int bc = format == Ktx2Format::Bc4Unorm ? 4 : (format == Ktx2Format::Bc5Unorm ? 5 : 7);
  for (const assets::MipLevel &mip : chain) {
    std::vector<u8> blocks(bc_compress::bc_image_bytes(mip.width, mip.height, bc));
    if (bc == 7) {
      bc_compress::bc7_compress_image(mip.pixels.data(), mip.width, mip.height, blocks.data());
    } else if (bc == 5) {
      bc_compress::bc5_compress_image(mip.pixels.data(), mip.width, mip.height, blocks.data());
    } else {
      bc_compress::bc4_compress_image(mip.pixels.data(), mip.width, mip.height, 0u, blocks.data());
    }
    cooked.payload_bytes += blocks.size();
    levels.push_back(std::move(blocks));
  }

  auto encoded = EncodeKtx2(format, image.width, image.height, levels);
  if (!encoded) {
    return std::unexpected(std::move(encoded).error());
  }
  cooked.ktx2 = std::move(*encoded);
  cooked.mip_count = static_cast<u32>(levels.size());
  return cooked;
}

} /* namespace mosaic::cook */

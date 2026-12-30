#include <mosaic/assets/texture_loader.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>

#define STBI_MAX_DIMENSIONS 16384
#define STBI_NO_STDIO
#define STB_IMAGE_IMPLEMENTATION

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

#include <stb_image.h>

#if defined(__clang__)
#pragma clang diagnostic pop
#elif defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif

namespace mosaic::assets {

namespace {

constexpr std::array<u8, 12> kKtx2Identifier = {
    0xABu, 0x4Bu, 0x54u, 0x58u, 0x20u, 0x32u, 0x30u, 0xBBu, 0x0Du, 0x0Au, 0x1Au, 0x0Au,
};
constexpr std::size_t kKtx2HeaderBytes = 80u;
constexpr std::size_t kKtx2LevelEntryBytes = 24u;
constexpr u32 kKtx2SupercompressionNone = 0u;

/* Standard Khronos VkFormat numeric values for supported KTX2 payloads. */
constexpr u32 kVkFormatR8G8B8A8Unorm = 37u;
constexpr u32 kVkFormatR8G8B8A8Srgb = 43u;
constexpr u32 kVkFormatB8G8R8A8Unorm = 44u;
constexpr u32 kVkFormatB8G8R8A8Srgb = 50u;
constexpr u32 kVkFormatBc1RgbUnormBlock = 131u;
constexpr u32 kVkFormatBc1RgbSrgbBlock = 132u;
constexpr u32 kVkFormatBc1RgbaUnormBlock = 133u;
constexpr u32 kVkFormatBc1RgbaSrgbBlock = 134u;
constexpr u32 kVkFormatBc3UnormBlock = 137u;
constexpr u32 kVkFormatBc3SrgbBlock = 138u;
constexpr u32 kVkFormatBc4UnormBlock = 139u;
constexpr u32 kVkFormatBc5UnormBlock = 141u;
constexpr u32 kVkFormatBc7UnormBlock = 145u;
constexpr u32 kVkFormatBc7SrgbBlock = 146u;

/* DirectDraw Surface (DDS) container constants. */
constexpr u32 kDdsMagic = 0x20534444u; /* "DDS " little-endian */
constexpr u32 kDdsHeaderStructBytes = 124u;
constexpr std::size_t kDdsMinFileBytes = 4u + kDdsHeaderStructBytes;
constexpr std::size_t kDdsDx10HeaderBytes = 20u;
constexpr u32 kDdsPixelFormatStructBytes = 32u;
constexpr u32 kDdpfFourcc = 0x00000004u;
constexpr u32 kDdpfRgb = 0x00000040u;
constexpr u32 kDdsCaps2Cubemap = 0x00000200u;
constexpr u32 kDdsCaps2CubemapAllFaces = 0x0000FC00u;
constexpr u32 kDdsCaps2Volume = 0x00200000u;
constexpr u32 kDdsResourceDimensionTexture2D = 3u;
constexpr u32 kDdsResourceMiscTextureCube = 0x00000004u;
constexpr u32 kMaxTextureArrayLayers = 2048u;

constexpr u32 MakeFourCc(char a, char b, char c, char d) noexcept {
  return static_cast<u32>(static_cast<u8>(a)) | (static_cast<u32>(static_cast<u8>(b)) << 8u) |
         (static_cast<u32>(static_cast<u8>(c)) << 16u) |
         (static_cast<u32>(static_cast<u8>(d)) << 24u);
}

constexpr u32 kFourCcDxt1 = MakeFourCc('D', 'X', 'T', '1');
constexpr u32 kFourCcDxt5 = MakeFourCc('D', 'X', 'T', '5');
constexpr u32 kFourCcAti1 = MakeFourCc('A', 'T', 'I', '1');
constexpr u32 kFourCcBc4u = MakeFourCc('B', 'C', '4', 'U');
constexpr u32 kFourCcAti2 = MakeFourCc('A', 'T', 'I', '2');
constexpr u32 kFourCcBc5u = MakeFourCc('B', 'C', '5', 'U');
constexpr u32 kFourCcDx10 = MakeFourCc('D', 'X', '1', '0');

/* Standard DXGI_FORMAT numeric values for DDS DX10 headers. */
constexpr u32 kDxgiFormatR8G8B8A8Typeless = 27u;
constexpr u32 kDxgiFormatR8G8B8A8Unorm = 28u;
constexpr u32 kDxgiFormatR8G8B8A8UnormSrgb = 29u;
constexpr u32 kDxgiFormatBc1Typeless = 70u;
constexpr u32 kDxgiFormatBc1Unorm = 71u;
constexpr u32 kDxgiFormatBc1UnormSrgb = 72u;
constexpr u32 kDxgiFormatBc3Typeless = 76u;
constexpr u32 kDxgiFormatBc3Unorm = 77u;
constexpr u32 kDxgiFormatBc3UnormSrgb = 78u;
constexpr u32 kDxgiFormatBc4Typeless = 79u;
constexpr u32 kDxgiFormatBc4Unorm = 80u;
constexpr u32 kDxgiFormatBc5Typeless = 82u;
constexpr u32 kDxgiFormatBc5Unorm = 83u;
constexpr u32 kDxgiFormatB8G8R8A8Unorm = 87u;
constexpr u32 kDxgiFormatB8G8R8A8Typeless = 90u;
constexpr u32 kDxgiFormatB8G8R8A8UnormSrgb = 91u;
constexpr u32 kDxgiFormatBc7Typeless = 97u;
constexpr u32 kDxgiFormatBc7Unorm = 98u;
constexpr u32 kDxgiFormatBc7UnormSrgb = 99u;

[[nodiscard]] u32 ReadLe32(std::span<const u8> buf, std::size_t offset) noexcept {
  return static_cast<u32>(buf[offset]) | (static_cast<u32>(buf[offset + 1u]) << 8u) |
         (static_cast<u32>(buf[offset + 2u]) << 16u) | (static_cast<u32>(buf[offset + 3u]) << 24u);
}

[[nodiscard]] u64 ReadLe64(std::span<const u8> buf, std::size_t offset) noexcept {
  const u64 lo = static_cast<u64>(ReadLe32(buf, offset));
  const u64 hi = static_cast<u64>(ReadLe32(buf, offset + 4u));
  return lo | (hi << 32u);
}

[[nodiscard]] TextureFormat VkFormatToTextureFormat(u32 vk_format) noexcept {
  switch (vk_format) {
  case kVkFormatR8G8B8A8Unorm:
    return TextureFormat::Rgba8Unorm;
  case kVkFormatR8G8B8A8Srgb:
    return TextureFormat::Rgba8Srgb;
  case kVkFormatB8G8R8A8Unorm:
    return TextureFormat::Bgra8Unorm;
  case kVkFormatB8G8R8A8Srgb:
    return TextureFormat::Bgra8Srgb;
  case kVkFormatBc1RgbUnormBlock:
  case kVkFormatBc1RgbaUnormBlock:
    return TextureFormat::Bc1Unorm;
  case kVkFormatBc1RgbSrgbBlock:
  case kVkFormatBc1RgbaSrgbBlock:
    return TextureFormat::Bc1Srgb;
  case kVkFormatBc3UnormBlock:
    return TextureFormat::Bc3Unorm;
  case kVkFormatBc3SrgbBlock:
    return TextureFormat::Bc3Srgb;
  case kVkFormatBc4UnormBlock:
    return TextureFormat::Bc4Unorm;
  case kVkFormatBc5UnormBlock:
    return TextureFormat::Bc5Unorm;
  case kVkFormatBc7UnormBlock:
    return TextureFormat::Bc7Unorm;
  case kVkFormatBc7SrgbBlock:
    return TextureFormat::Bc7Srgb;
  default:
    return TextureFormat::Unknown;
  }
}

/* Khronos Data Format values a basic descriptor block must agree on with the VkFormat. */
constexpr u32 kDfdModelRgbsda = 1u;
constexpr u32 kDfdModelBc1a = 128u;
constexpr u32 kDfdModelBc3 = 130u;
constexpr u32 kDfdModelBc4 = 131u;
constexpr u32 kDfdModelBc5 = 132u;
constexpr u32 kDfdModelBc7 = 134u;
constexpr u32 kDfdTransferSrgb = 2u;
/* Total-size word, block header and one sample. */
constexpr u32 kDfdMinBytes = 4u + 24u + 16u;

struct KtxFormatLayout {
  u32 color_model;
  u32 block_extent;
  u32 block_bytes;
  bool srgb;
};

/* format is one VkFormatToTextureFormat produced. */
[[nodiscard]] KtxFormatLayout LayoutOf(TextureFormat format) noexcept {
  switch (format) {
  case TextureFormat::Rgba8Srgb:
  case TextureFormat::Bgra8Srgb:
    return {kDfdModelRgbsda, 1u, 4u, true};
  case TextureFormat::Bc1Unorm:
    return {kDfdModelBc1a, 4u, 8u, false};
  case TextureFormat::Bc1Srgb:
    return {kDfdModelBc1a, 4u, 8u, true};
  case TextureFormat::Bc3Unorm:
    return {kDfdModelBc3, 4u, 16u, false};
  case TextureFormat::Bc3Srgb:
    return {kDfdModelBc3, 4u, 16u, true};
  case TextureFormat::Bc4Unorm:
    return {kDfdModelBc4, 4u, 8u, false};
  case TextureFormat::Bc5Unorm:
    return {kDfdModelBc5, 4u, 16u, false};
  case TextureFormat::Bc7Unorm:
    return {kDfdModelBc7, 4u, 16u, false};
  case TextureFormat::Bc7Srgb:
    return {kDfdModelBc7, 4u, 16u, true};
  default:
    return {kDfdModelRgbsda, 1u, 4u, false};
  }
}

[[nodiscard]] std::unexpected<mosaic::Error> MalformedKtx2(const char *what) {
  return std::unexpected(mosaic::Error{mosaic::ErrorCategory::ParseFailure,
                                       std::string("DecodeKtx2FromMemory: ") + what});
}

/* Validates the Data Format Descriptor, key/value and supercompression regions and returns the
 * offset of the first byte level data may occupy. */
[[nodiscard]] Result<u64> CheckKtx2Metadata(std::span<const u8> file, u64 level_index_end,
                                            const KtxFormatLayout &layout) {
  const u64 size = file.size();
  const u32 dfd_offset = ReadLe32(file, 48u);
  const u32 dfd_length = ReadLe32(file, 52u);
  const u32 kvd_offset = ReadLe32(file, 56u);
  const u32 kvd_length = ReadLe32(file, 60u);

  if (dfd_offset != level_index_end || dfd_length < kDfdMinBytes || dfd_length % 4u != 0u ||
      dfd_length > size - level_index_end) {
    return MalformedKtx2("missing or misplaced Data Format Descriptor");
  }
  const std::size_t dfd = dfd_offset;
  const u32 block_size = ReadLe32(file, dfd + 8u) >> 16u;
  if (ReadLe32(file, dfd) != dfd_length || ReadLe32(file, dfd + 4u) != 0u ||
      block_size < kDfdMinBytes - 4u || (block_size - 24u) % 16u != 0u ||
      block_size > dfd_length - 4u) {
    return MalformedKtx2("malformed basic Data Format Descriptor block");
  }
  const u32 model_word = ReadLe32(file, dfd + 12u);
  const u32 extent = layout.block_extent - 1u;
  if ((model_word & 0xFFu) != layout.color_model ||
      (((model_word >> 16u) & 0xFFu) == kDfdTransferSrgb) != layout.srgb ||
      ReadLe32(file, dfd + 16u) != (extent | (extent << 8u)) ||
      (ReadLe32(file, dfd + 20u) & 0xFFu) != layout.block_bytes) {
    return MalformedKtx2("Data Format Descriptor contradicts vkFormat");
  }

  u64 end = u64{dfd_offset} + dfd_length;
  if (kvd_length == 0u) {
    if (kvd_offset != 0u) {
      return MalformedKtx2("key/value offset without key/value data");
    }
  } else {
    if (kvd_offset != end || kvd_length > size - end) {
      return MalformedKtx2("misplaced key/value data");
    }
    end += kvd_length;
  }
  if (ReadLe64(file, 64u) != 0u || ReadLe64(file, 72u) != 0u) {
    return MalformedKtx2("supercompression global data without supercompression");
  }
  return end;
}

[[nodiscard]] TextureFormat DxgiFormatToTextureFormat(u32 dxgi_format, bool srgb_hint) noexcept {
  switch (dxgi_format) {
  case kDxgiFormatR8G8B8A8Unorm:
    return TextureFormat::Rgba8Unorm;
  case kDxgiFormatR8G8B8A8UnormSrgb:
    return TextureFormat::Rgba8Srgb;
  case kDxgiFormatR8G8B8A8Typeless:
    return srgb_hint ? TextureFormat::Rgba8Srgb : TextureFormat::Rgba8Unorm;
  case kDxgiFormatB8G8R8A8Unorm:
    return TextureFormat::Bgra8Unorm;
  case kDxgiFormatB8G8R8A8UnormSrgb:
    return TextureFormat::Bgra8Srgb;
  case kDxgiFormatB8G8R8A8Typeless:
    return srgb_hint ? TextureFormat::Bgra8Srgb : TextureFormat::Bgra8Unorm;
  case kDxgiFormatBc1Unorm:
    return TextureFormat::Bc1Unorm;
  case kDxgiFormatBc1UnormSrgb:
    return TextureFormat::Bc1Srgb;
  case kDxgiFormatBc1Typeless:
    return srgb_hint ? TextureFormat::Bc1Srgb : TextureFormat::Bc1Unorm;
  case kDxgiFormatBc3Unorm:
    return TextureFormat::Bc3Unorm;
  case kDxgiFormatBc3UnormSrgb:
    return TextureFormat::Bc3Srgb;
  case kDxgiFormatBc3Typeless:
    return srgb_hint ? TextureFormat::Bc3Srgb : TextureFormat::Bc3Unorm;
  case kDxgiFormatBc4Unorm:
  case kDxgiFormatBc4Typeless:
    return TextureFormat::Bc4Unorm;
  case kDxgiFormatBc5Unorm:
  case kDxgiFormatBc5Typeless:
    return TextureFormat::Bc5Unorm;
  case kDxgiFormatBc7Unorm:
    return TextureFormat::Bc7Unorm;
  case kDxgiFormatBc7UnormSrgb:
    return TextureFormat::Bc7Srgb;
  case kDxgiFormatBc7Typeless:
    return srgb_hint ? TextureFormat::Bc7Srgb : TextureFormat::Bc7Unorm;
  default:
    return TextureFormat::Unknown;
  }
}

[[nodiscard]] bool ValidateTextureDimensions(u32 width, u32 height) noexcept {
  if (width == 0u || height == 0u || width > kMaxImageDimension || height > kMaxImageDimension) {
    return false;
  }
  return static_cast<u64>(width) * static_cast<u64>(height) <= kMaxImagePixels;
}

[[nodiscard]] const std::array<f32, 256> &SrgbToLinearLut() noexcept {
  static const std::array<f32, 256> lut = []() {
    std::array<f32, 256> table{};
    for (u32 i = 0u; i < 256u; ++i) {
      const f32 c = static_cast<f32>(i) / 255.0f;
      if (c <= 0.04045f) {
        table[i] = c / 12.92f;
      } else {
        table[i] = std::pow((c + 0.055f) / 1.055f, 2.4f);
      }
    }
    return table;
  }();
  return lut;
}

[[nodiscard]] u8 LinearToSrgbU8(f32 linear) noexcept {
  const f32 clamped = std::clamp(linear, 0.0f, 1.0f);
  const f32 encoded = (clamped <= 0.0031308f) ? (clamped * 12.92f)
                                              : (1.055f * std::pow(clamped, 1.0f / 2.4f) - 0.055f);
  return static_cast<u8>(std::clamp(static_cast<i32>(std::lround(encoded * 255.0f)), 0, 255));
}

} /* namespace */

bool IsBlockCompressedFormat(TextureFormat format) noexcept {
  switch (format) {
  case TextureFormat::Bc1Unorm:
  case TextureFormat::Bc1Srgb:
  case TextureFormat::Bc3Unorm:
  case TextureFormat::Bc3Srgb:
  case TextureFormat::Bc4Unorm:
  case TextureFormat::Bc5Unorm:
  case TextureFormat::Bc7Unorm:
  case TextureFormat::Bc7Srgb:
    return true;
  default:
    return false;
  }
}

u64 ComputeTextureMipBytes(u32 width, u32 height, TextureFormat format) noexcept {
  if (width == 0u || height == 0u) {
    return 0ull;
  }
  switch (format) {
  case TextureFormat::Rgba8Unorm:
  case TextureFormat::Rgba8Srgb:
  case TextureFormat::Bgra8Unorm:
  case TextureFormat::Bgra8Srgb: {
    const u64 pixels = static_cast<u64>(width) * static_cast<u64>(height);
    if (pixels > std::numeric_limits<u64>::max() / 4ull) {
      return 0ull;
    }
    return pixels * 4ull;
  }
  case TextureFormat::Bc1Unorm:
  case TextureFormat::Bc1Srgb:
  case TextureFormat::Bc4Unorm: {
    const u64 bx = (static_cast<u64>(width) + 3ull) / 4ull;
    const u64 by = (static_cast<u64>(height) + 3ull) / 4ull;
    const u64 blocks = bx * by;
    if (blocks > std::numeric_limits<u64>::max() / 8ull) {
      return 0ull;
    }
    return blocks * 8ull;
  }
  case TextureFormat::Bc3Unorm:
  case TextureFormat::Bc3Srgb:
  case TextureFormat::Bc5Unorm:
  case TextureFormat::Bc7Unorm:
  case TextureFormat::Bc7Srgb: {
    const u64 bx = (static_cast<u64>(width) + 3ull) / 4ull;
    const u64 by = (static_cast<u64>(height) + 3ull) / 4ull;
    const u64 blocks = bx * by;
    if (blocks > std::numeric_limits<u64>::max() / 16ull) {
      return 0ull;
    }
    return blocks * 16ull;
  }
  default:
    return 0ull;
  }
}

std::expected<DecodedImage, mosaic::Error> DecodeImageFromMemory(std::span<const u8> encoded_bytes,
                                                                 bool flip_vertical) {
  if (encoded_bytes.empty()) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::InvalidArgument,
        "DecodeImageFromMemory: input byte buffer is empty",
    });
  }

  if (encoded_bytes.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::InvalidArgument,
        "DecodeImageFromMemory: input byte buffer exceeds stb_image size limit",
    });
  }

  int width = 0;
  int height = 0;
  int src_channels = 0;
  constexpr int kDesiredChannels = 4;

  if (!stbi_info_from_memory(encoded_bytes.data(), static_cast<int>(encoded_bytes.size()), &width,
                             &height, &src_channels) ||
      width <= 0 || height <= 0 || static_cast<u32>(width) > kMaxImageDimension ||
      static_cast<u32>(height) > kMaxImageDimension ||
      static_cast<u64>(width) * height > kMaxImagePixels)
    return std::unexpected(Error{ErrorCategory::ParseFailure, "Invalid or oversized image"});
  stbi_uc *decoded = stbi_load_from_memory(static_cast<const stbi_uc *>(encoded_bytes.data()),
                                           static_cast<int>(encoded_bytes.size()), &width, &height,
                                           &src_channels, kDesiredChannels);

  if (decoded == nullptr || width <= 0 || height <= 0) {
    if (decoded != nullptr) {
      stbi_image_free(decoded);
    }
    const char *reason = stbi_failure_reason();
    std::string msg = "DecodeImageFromMemory: failed to decode image";
    if (reason != nullptr && reason[0] != '\0') {
      msg += ": ";
      msg += reason;
    }
    return std::unexpected(mosaic::Error{mosaic::ErrorCategory::ParseFailure, std::move(msg)});
  }

  const u32 w = static_cast<u32>(width);
  const u32 h = static_cast<u32>(height);
  const size_t row_bytes = static_cast<size_t>(w) * 4u;
  const size_t total_bytes = row_bytes * static_cast<size_t>(h);

  DecodedImage result;
  result.width = w;
  result.height = h;
  result.channels = 4u;
  result.pixels.resize(total_bytes);

  if (!flip_vertical) {
    std::memcpy(result.pixels.data(), decoded, total_bytes);
  } else {
    for (u32 y = 0u; y < h; ++y) {
      const size_t src_row = static_cast<size_t>(h - 1u - y) * row_bytes;
      const size_t dst_row = static_cast<size_t>(y) * row_bytes;
      std::memcpy(result.pixels.data() + dst_row, decoded + src_row, row_bytes);
    }
  }

  stbi_image_free(decoded);
  return result;
}

std::expected<DecodedTexture, mosaic::Error> DecodeKtx2FromMemory(std::span<const u8> ktx2_bytes) {
  if (ktx2_bytes.size() < kKtx2HeaderBytes) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeKtx2FromMemory: buffer smaller than 80-byte KTX2 header",
    });
  }

  if (std::memcmp(ktx2_bytes.data(), kKtx2Identifier.data(), kKtx2Identifier.size()) != 0) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeKtx2FromMemory: invalid KTX2 file identifier",
    });
  }

  const u32 vk_format = ReadLe32(ktx2_bytes, 12u);
  const u32 pixel_width = ReadLe32(ktx2_bytes, 20u);
  const u32 pixel_height = ReadLe32(ktx2_bytes, 24u);
  const u32 pixel_depth = ReadLe32(ktx2_bytes, 28u);
  const u32 raw_layers = ReadLe32(ktx2_bytes, 32u);
  const u32 face_count = ReadLe32(ktx2_bytes, 36u);
  const u32 raw_levels = ReadLe32(ktx2_bytes, 40u);
  const u32 supercompression = ReadLe32(ktx2_bytes, 44u);

  if (supercompression != kKtx2SupercompressionNone) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::UnsupportedFormat,
        "DecodeKtx2FromMemory: unsupported KTX2 supercompression scheme " +
            std::to_string(supercompression),
    });
  }

  const TextureFormat format = VkFormatToTextureFormat(vk_format);
  if (format == TextureFormat::Unknown) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::UnsupportedFormat,
        "DecodeKtx2FromMemory: unsupported KTX2 VkFormat " + std::to_string(vk_format),
    });
  }

  if (!ValidateTextureDimensions(pixel_width, pixel_height)) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeKtx2FromMemory: invalid or oversized KTX2 dimensions",
    });
  }

  if (pixel_depth > 1u) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::UnsupportedFormat,
        "DecodeKtx2FromMemory: 3D KTX2 textures are not supported",
    });
  }

  if (face_count != 1u && face_count != 6u) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeKtx2FromMemory: faceCount must be 1 or 6",
    });
  }

  const u32 layer_count = (raw_layers == 0u) ? 1u : raw_layers;
  if (layer_count > kMaxTextureArrayLayers) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeKtx2FromMemory: layerCount exceeds maximum supported array layers",
    });
  }

  if (ReadLe32(ktx2_bytes, 16u) != 1u) {
    return MalformedKtx2("typeSize must be 1 for 8-bit and block-compressed formats");
  }
  if (face_count == 6u && pixel_width != pixel_height) {
    return MalformedKtx2("cubemap faces must be square");
  }

  const u32 level_count = (raw_levels == 0u) ? 1u : raw_levels;
  const u32 max_mips = static_cast<u32>(std::bit_width(std::max(pixel_width, pixel_height)));
  if (level_count > max_mips) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeKtx2FromMemory: levelCount exceeds maximum mip levels for dimensions",
    });
  }

  const u64 level_index_bytes = static_cast<u64>(level_count) * kKtx2LevelEntryBytes;
  if (kKtx2HeaderBytes + level_index_bytes > static_cast<u64>(ktx2_bytes.size())) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeKtx2FromMemory: truncated KTX2 level index",
    });
  }

  const KtxFormatLayout layout = LayoutOf(format);
  const auto data_begin =
      CheckKtx2Metadata(ktx2_bytes, kKtx2HeaderBytes + level_index_bytes, layout);
  if (!data_begin) {
    return std::unexpected(data_begin.error());
  }

  /* Levels are stored smallest first without overlap, each aligned to lcm(block size, 4), which
   * for every supported block size is the block size itself. */
  u64 previous_end = *data_begin;
  for (u32 level = level_count; level-- > 0u;) {
    const std::size_t entry_off =
        kKtx2HeaderBytes + static_cast<std::size_t>(level) * kKtx2LevelEntryBytes;
    const u64 byte_offset = ReadLe64(ktx2_bytes, entry_off + 0u);
    const u64 byte_length = ReadLe64(ktx2_bytes, entry_off + 8u);
    if (byte_offset > static_cast<u64>(ktx2_bytes.size()) ||
        byte_length > static_cast<u64>(ktx2_bytes.size()) - byte_offset) {
      return MalformedKtx2("KTX2 level payload exceeds buffer bounds");
    }
    if (byte_offset < previous_end || byte_offset % layout.block_bytes != 0u) {
      return MalformedKtx2("KTX2 level is misaligned, overlapping or out of order");
    }
    previous_end = byte_offset + byte_length;
  }

  DecodedTexture result{};
  result.width = pixel_width;
  result.height = pixel_height;
  result.layers = layer_count;
  result.faces = face_count;
  result.format = format;
  result.mips.reserve(level_count);

  const u64 slice_multiplier = static_cast<u64>(layer_count) * static_cast<u64>(face_count);
  for (u32 level = 0u; level < level_count; ++level) {
    const std::size_t entry_off =
        kKtx2HeaderBytes + static_cast<std::size_t>(level) * kKtx2LevelEntryBytes;
    const u64 byte_offset = ReadLe64(ktx2_bytes, entry_off + 0u);
    const u64 byte_length = ReadLe64(ktx2_bytes, entry_off + 8u);
    const u64 uncompressed_length = ReadLe64(ktx2_bytes, entry_off + 16u);

    if (byte_length != uncompressed_length) {
      return std::unexpected(mosaic::Error{
          mosaic::ErrorCategory::ParseFailure,
          "DecodeKtx2FromMemory: KTX2 level byteLength != uncompressedByteLength for uncompressed "
          "stream",
      });
    }

    const u32 mip_w = std::max(1u, pixel_width >> level);
    const u32 mip_h = std::max(1u, pixel_height >> level);
    const u64 single_slice_bytes = ComputeTextureMipBytes(mip_w, mip_h, format);
    if (single_slice_bytes == 0ull ||
        single_slice_bytes > std::numeric_limits<u64>::max() / slice_multiplier) {
      return std::unexpected(mosaic::Error{
          mosaic::ErrorCategory::ParseFailure,
          "DecodeKtx2FromMemory: KTX2 mip byte size overflow",
      });
    }
    const u64 expected_bytes = single_slice_bytes * slice_multiplier;
    if (byte_length != expected_bytes) {
      return std::unexpected(mosaic::Error{
          mosaic::ErrorCategory::ParseFailure,
          "DecodeKtx2FromMemory: KTX2 level byteLength does not match its mip extent",
      });
    }

    TextureMipLevel mip{};
    mip.width = mip_w;
    mip.height = mip_h;
    mip.data.resize(static_cast<std::size_t>(byte_length));
    if (byte_length > 0ull) {
      std::memcpy(mip.data.data(), ktx2_bytes.data() + static_cast<std::size_t>(byte_offset),
                  static_cast<std::size_t>(byte_length));
    }
    result.mips.push_back(std::move(mip));
  }

  return result;
}

Result<DecodedCompressedTexture> DecodeDdsFromMemory(std::span<const u8> dds_bytes,
                                                     bool srgb_hint) {
  if (dds_bytes.size() < kDdsMinFileBytes) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeDdsFromMemory: buffer smaller than 128-byte DDS header",
    });
  }

  if (ReadLe32(dds_bytes, 0u) != kDdsMagic) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeDdsFromMemory: invalid DDS magic header",
    });
  }

  if (ReadLe32(dds_bytes, 4u) != kDdsHeaderStructBytes) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeDdsFromMemory: invalid DDS_HEADER size (expected 124)",
    });
  }

  const u32 height = ReadLe32(dds_bytes, 12u);
  const u32 width = ReadLe32(dds_bytes, 16u);
  const u32 raw_mip_count = ReadLe32(dds_bytes, 28u);
  const u32 pf_size = ReadLe32(dds_bytes, 76u);
  const u32 pf_flags = ReadLe32(dds_bytes, 80u);
  const u32 fourcc = ReadLe32(dds_bytes, 84u);
  const u32 rgb_bit_count = ReadLe32(dds_bytes, 88u);
  const u32 r_mask = ReadLe32(dds_bytes, 92u);
  const u32 g_mask = ReadLe32(dds_bytes, 96u);
  const u32 b_mask = ReadLe32(dds_bytes, 100u);
  const u32 a_mask = ReadLe32(dds_bytes, 104u);
  const u32 caps2 = ReadLe32(dds_bytes, 112u);

  if (pf_size != kDdsPixelFormatStructBytes) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeDdsFromMemory: invalid DDS_PIXELFORMAT size (expected 32)",
    });
  }

  if (!ValidateTextureDimensions(width, height)) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeDdsFromMemory: invalid or oversized DDS dimensions",
    });
  }

  if ((caps2 & kDdsCaps2Volume) != 0u) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::UnsupportedFormat,
        "DecodeDdsFromMemory: 3D volume DDS textures are not supported",
    });
  }

  u32 layers = 1u;
  u32 faces = 1u;
  if ((caps2 & kDdsCaps2Cubemap) != 0u) {
    if ((caps2 & kDdsCaps2CubemapAllFaces) != kDdsCaps2CubemapAllFaces) {
      return std::unexpected(mosaic::Error{
          mosaic::ErrorCategory::ParseFailure,
          "DecodeDdsFromMemory: partial DDS cubemaps are not supported",
      });
    }
    faces = 6u;
  }

  const u32 mip_count = (raw_mip_count == 0u) ? 1u : raw_mip_count;
  const u32 max_mips = static_cast<u32>(std::bit_width(std::max(width, height)));
  if (mip_count > max_mips) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeDdsFromMemory: mipMapCount exceeds maximum mip levels for dimensions",
    });
  }

  std::size_t payload_offset = kDdsMinFileBytes;
  TextureFormat format = TextureFormat::Unknown;

  if ((pf_flags & kDdpfFourcc) != 0u) {
    if (fourcc == kFourCcDxt1) {
      format = srgb_hint ? TextureFormat::Bc1Srgb : TextureFormat::Bc1Unorm;
    } else if (fourcc == kFourCcDxt5) {
      format = srgb_hint ? TextureFormat::Bc3Srgb : TextureFormat::Bc3Unorm;
    } else if (fourcc == kFourCcAti1 || fourcc == kFourCcBc4u) {
      format = TextureFormat::Bc4Unorm;
    } else if (fourcc == kFourCcAti2 || fourcc == kFourCcBc5u) {
      format = TextureFormat::Bc5Unorm;
    } else if (fourcc == kFourCcDx10) {
      if (dds_bytes.size() < kDdsMinFileBytes + kDdsDx10HeaderBytes) {
        return std::unexpected(mosaic::Error{
            mosaic::ErrorCategory::ParseFailure,
            "DecodeDdsFromMemory: truncated DDS_HEADER_DXT10 extension",
        });
      }
      payload_offset = kDdsMinFileBytes + kDdsDx10HeaderBytes;

      const u32 dxgi_format = ReadLe32(dds_bytes, 128u);
      const u32 resource_dim = ReadLe32(dds_bytes, 132u);
      const u32 misc_flag = ReadLe32(dds_bytes, 136u);
      const u32 array_size = ReadLe32(dds_bytes, 140u);

      if (resource_dim != kDdsResourceDimensionTexture2D) {
        return std::unexpected(mosaic::Error{
            mosaic::ErrorCategory::UnsupportedFormat,
            "DecodeDdsFromMemory: only 2D DDS_HEADER_DXT10 textures are supported",
        });
      }

      layers = (array_size == 0u) ? 1u : array_size;
      if (layers > kMaxTextureArrayLayers) {
        return std::unexpected(mosaic::Error{
            mosaic::ErrorCategory::ParseFailure,
            "DecodeDdsFromMemory: DDS arraySize exceeds maximum supported array layers",
        });
      }

      if ((misc_flag & kDdsResourceMiscTextureCube) != 0u) {
        faces = 6u;
      }

      format = DxgiFormatToTextureFormat(dxgi_format, srgb_hint);
      if (format == TextureFormat::Unknown) {
        return std::unexpected(mosaic::Error{
            mosaic::ErrorCategory::UnsupportedFormat,
            "DecodeDdsFromMemory: unsupported DXGI_FORMAT " + std::to_string(dxgi_format),
        });
      }
    } else {
      return std::unexpected(mosaic::Error{
          mosaic::ErrorCategory::UnsupportedFormat,
          "DecodeDdsFromMemory: unsupported DDS FourCC",
      });
    }
  } else if ((pf_flags & kDdpfRgb) != 0u) {
    if (rgb_bit_count != 32u) {
      return std::unexpected(mosaic::Error{
          mosaic::ErrorCategory::UnsupportedFormat,
          "DecodeDdsFromMemory: only 32-bit uncompressed RGBA8/BGRA8 DDS is supported",
      });
    }
    const bool valid_alpha_mask = (a_mask == 0xFF000000u || a_mask == 0u);
    if (r_mask == 0x000000FFu && g_mask == 0x0000FF00u && b_mask == 0x00FF0000u &&
        valid_alpha_mask) {
      format = srgb_hint ? TextureFormat::Rgba8Srgb : TextureFormat::Rgba8Unorm;
    } else if (r_mask == 0x00FF0000u && g_mask == 0x0000FF00u && b_mask == 0x000000FFu &&
               valid_alpha_mask) {
      format = srgb_hint ? TextureFormat::Bgra8Srgb : TextureFormat::Bgra8Unorm;
    } else {
      return std::unexpected(mosaic::Error{
          mosaic::ErrorCategory::UnsupportedFormat,
          "DecodeDdsFromMemory: unsupported 32-bit DDS channel masks",
      });
    }
  } else {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::UnsupportedFormat,
        "DecodeDdsFromMemory: unsupported DDS pixel format flags",
    });
  }

  /* Pre-validate mip sizes and total payload length across all slices before allocating. */
  const u64 slice_count = static_cast<u64>(layers) * static_cast<u64>(faces);
  std::vector<u64> mip_slice_bytes(mip_count, 0ull);
  u64 single_slice_chain_bytes = 0ull;

  for (u32 level = 0u; level < mip_count; ++level) {
    const u32 mip_w = std::max(1u, width >> level);
    const u32 mip_h = std::max(1u, height >> level);
    const u64 bytes = ComputeTextureMipBytes(mip_w, mip_h, format);
    if (bytes == 0ull || bytes > std::numeric_limits<u64>::max() / slice_count ||
        bytes > std::numeric_limits<u64>::max() - single_slice_chain_bytes) {
      return std::unexpected(mosaic::Error{
          mosaic::ErrorCategory::ParseFailure,
          "DecodeDdsFromMemory: DDS mip byte size overflow",
      });
    }
    mip_slice_bytes[level] = bytes;
    single_slice_chain_bytes += bytes;
  }

  if (single_slice_chain_bytes > std::numeric_limits<u64>::max() / slice_count) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeDdsFromMemory: DDS total payload byte size overflow",
    });
  }
  const u64 total_required_bytes = single_slice_chain_bytes * slice_count;
  const u64 available_bytes = static_cast<u64>(dds_bytes.size() - payload_offset);
  if (total_required_bytes > available_bytes) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::ParseFailure,
        "DecodeDdsFromMemory: truncated DDS mipmap payload",
    });
  }

  DecodedCompressedTexture result{};
  result.width = width;
  result.height = height;
  result.layers = layers;
  result.faces = faces;
  result.format = format;
  result.mips.resize(mip_count);

  for (u32 level = 0u; level < mip_count; ++level) {
    result.mips[level].width = std::max(1u, width >> level);
    result.mips[level].height = std::max(1u, height >> level);
    result.mips[level].data.resize(static_cast<std::size_t>(mip_slice_bytes[level] * slice_count));
  }

  /* DDS stores all mips of slice 0, then all mips of slice 1, etc. */
  std::size_t src_cursor = payload_offset;
  for (u64 slice = 0ull; slice < slice_count; ++slice) {
    for (u32 level = 0u; level < mip_count; ++level) {
      const std::size_t chunk_bytes = static_cast<std::size_t>(mip_slice_bytes[level]);
      const std::size_t dst_offset = static_cast<std::size_t>(slice) * chunk_bytes;
      std::memcpy(result.mips[level].data.data() + dst_offset, dds_bytes.data() + src_cursor,
                  chunk_bytes);
      src_cursor += chunk_bytes;
    }
  }

  return result;
}

Result<DecodedTexture> DecodeTextureFromMemory(std::span<const u8> encoded_bytes, bool srgb_hint,
                                               bool flip_vertical) {
  if (encoded_bytes.empty()) {
    return std::unexpected(mosaic::Error{
        mosaic::ErrorCategory::InvalidArgument,
        "DecodeTextureFromMemory: input byte buffer is empty",
    });
  }

  if (encoded_bytes.size() >= kKtx2Identifier.size() &&
      std::memcmp(encoded_bytes.data(), kKtx2Identifier.data(), kKtx2Identifier.size()) == 0) {
    return DecodeKtx2FromMemory(encoded_bytes);
  }

  if (encoded_bytes.size() >= 4u) {
    const u32 magic = ReadLe32(encoded_bytes, 0u);
    if (magic == kDdsMagic) {
      return DecodeDdsFromMemory(encoded_bytes, srgb_hint);
    }
  }

  auto decoded_img = DecodeImageFromMemory(encoded_bytes, flip_vertical);
  if (!decoded_img.has_value()) {
    return std::unexpected(std::move(decoded_img.error()));
  }

  DecodedTexture tex{};
  tex.width = decoded_img->width;
  tex.height = decoded_img->height;
  tex.layers = 1u;
  tex.faces = 1u;
  tex.format = srgb_hint ? TextureFormat::Rgba8Srgb : TextureFormat::Rgba8Unorm;

  TextureMipLevel mip0{};
  mip0.width = decoded_img->width;
  mip0.height = decoded_img->height;
  mip0.data = std::move(decoded_img->pixels);
  tex.mips.push_back(std::move(mip0));
  return tex;
}

std::vector<MipLevel> GenerateMipChainRgba8(const DecodedImage &base, bool srgb) {
  std::vector<MipLevel> chain;
  if (!ValidateTextureDimensions(base.width, base.height) || base.channels != 4u) {
    return chain;
  }

  const u64 base_bytes_u64 = static_cast<u64>(base.width) * static_cast<u64>(base.height) * 4ull;
  if (base_bytes_u64 > static_cast<u64>(base.pixels.size())) {
    return chain;
  }
  const size_t base_bytes = static_cast<size_t>(base_bytes_u64);

  MipLevel mip0;
  mip0.width = base.width;
  mip0.height = base.height;
  mip0.pixels.assign(base.pixels.begin(),
                     base.pixels.begin() + static_cast<std::ptrdiff_t>(base_bytes));
  chain.push_back(std::move(mip0));

  const auto &srgb_lut = SrgbToLinearLut();

  while (chain.back().width > 1u || chain.back().height > 1u) {
    const MipLevel &src = chain.back();
    const u32 src_w = src.width;
    const u32 src_h = src.height;
    const u32 dst_w = std::max(1u, src_w >> 1u);
    const u32 dst_h = std::max(1u, src_h >> 1u);

    MipLevel next;
    next.width = dst_w;
    next.height = dst_h;
    next.pixels.resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 4u);

    for (u32 y = 0u; y < dst_h; ++y) {
      const u32 sy0 = y * 2u;
      const u32 sy1 = std::min(sy0 + 1u, src_h - 1u);
      for (u32 x = 0u; x < dst_w; ++x) {
        const u32 sx0 = x * 2u;
        const u32 sx1 = std::min(sx0 + 1u, src_w - 1u);

        const size_t i00 = (static_cast<size_t>(sy0) * static_cast<size_t>(src_w) + sx0) * 4u;
        const size_t i10 = (static_cast<size_t>(sy0) * static_cast<size_t>(src_w) + sx1) * 4u;
        const size_t i01 = (static_cast<size_t>(sy1) * static_cast<size_t>(src_w) + sx0) * 4u;
        const size_t i11 = (static_cast<size_t>(sy1) * static_cast<size_t>(src_w) + sx1) * 4u;
        const size_t dst_idx = (static_cast<size_t>(y) * static_cast<size_t>(dst_w) + x) * 4u;

        if (srgb) {
          for (size_t c = 0u; c < 3u; ++c) {
            const f32 avg_linear =
                0.25f * (srgb_lut[src.pixels[i00 + c]] + srgb_lut[src.pixels[i10 + c]] +
                         srgb_lut[src.pixels[i01 + c]] + srgb_lut[src.pixels[i11 + c]]);
            next.pixels[dst_idx + c] = LinearToSrgbU8(avg_linear);
          }
          const u32 alpha_sum =
              static_cast<u32>(src.pixels[i00 + 3u]) + static_cast<u32>(src.pixels[i10 + 3u]) +
              static_cast<u32>(src.pixels[i01 + 3u]) + static_cast<u32>(src.pixels[i11 + 3u]);
          next.pixels[dst_idx + 3u] = static_cast<u8>((alpha_sum + 2u) >> 2u);
        } else {
          for (size_t c = 0u; c < 4u; ++c) {
            const u32 sum =
                static_cast<u32>(src.pixels[i00 + c]) + static_cast<u32>(src.pixels[i10 + c]) +
                static_cast<u32>(src.pixels[i01 + c]) + static_cast<u32>(src.pixels[i11 + c]);
            next.pixels[dst_idx + c] = static_cast<u8>((sum + 2u) >> 2u);
          }
        }
      }
    }

    chain.push_back(std::move(next));
  }

  return chain;
}

} /* namespace mosaic::assets */

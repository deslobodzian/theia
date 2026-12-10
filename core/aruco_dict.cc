#include "core/aruco_dict.hpp"

#include <array>
#include <bit>
#include <limits>
#include <span>

namespace vision {
namespace {

constexpr int kDict4x4Bits = 4;
constexpr int kDict5x5Bits = 5;
constexpr int kDict6x6Bits = 6;

constexpr int kDict4x4_50Count = 50;
constexpr int kDict5x5_100Count = 100;
constexpr int kDict6x6_250Count = 250;
constexpr int kDictAprilTag36h11Count = 100;

// Maximum Hamming distances safely below half the minimum inter-marker /
// self-rotation distance (4 for 4x4_50, 7 for 5x5_100, 11 for 6x6_250 and
// apriltag_36h11), keeping false-positive decode rates negligible.
constexpr int kDict4x4_50MaxCorrectionBits = 1;
constexpr int kDict5x5_100MaxCorrectionBits = 2;
constexpr int kDict6x6_250MaxCorrectionBits = 2;
constexpr int kDictAprilTag36h11MaxCorrectionBits = 2;

// Bit-packed canonical OpenCV 4.11 ArUco dictionaries.
// For an N x N marker, bit (r * N + c) is 1 iff cell (row=r, col=c) is white
// in cv::aruco::generateImageMarker(dict, id, N + 2)[1 + r, 1 + c] > 127.
// Note: OpenCV DICT_APRILTAG_36h11 is rotated 180 degrees relative to April
// Robotics Lab tag36h11.c; storing OpenCV's canonical orientation guarantees
// 100% compatibility with OpenCV / PhotonVision / Limelight ChArUco boards.

constexpr std::array<uint64_t, kDict4x4_50Count> kDict4x4_50Masks = {
    0x4cadULL, 0x59f0ULL, 0xb4ccULL, 0x6299ULL,
    0x792aULL, 0xb39eULL, 0x7479ULL, 0x4f23ULL,
    0x5b7fULL, 0x6af3ULL, 0x899fULL, 0xe588ULL,
    0xed70ULL, 0xf054ULL, 0x8d24ULL, 0x7c64ULL,
    0xa662ULL, 0x0066ULL, 0x7a36ULL, 0xf56eULL,
    0xd161ULL, 0xd40dULL, 0xab33ULL, 0x41bbULL,
    0xe27fULL, 0x8e29ULL, 0x2735ULL, 0x2aa5ULL,
    0xc484ULL, 0xf62cULL, 0xa822ULL, 0x4deaULL,
    0xf379ULL, 0xd30fULL, 0x7510ULL, 0x9490ULL,
    0xae18ULL, 0xff20ULL, 0x6fb0ULL, 0x5a38ULL,
    0x18e8ULL, 0x1454ULL, 0x314cULL, 0x4d1cULL,
    0x1724ULL, 0xd774ULL, 0xfcb4ULL, 0x26d2ULL,
    0x740aULL, 0xc80aULL,
};

constexpr std::array<uint64_t, kDict5x5_100Count> kDict5x5_100Masks = {
    0x07a9b45ULL, 0x0cec070ULL, 0x176e1ebULL, 0x1df5381ULL,
    0x0495aebULL, 0x1682057ULL, 0x06fd796ULL, 0x1ac508eULL,
    0x0990d61ULL, 0x14bf919ULL, 0x180ee79ULL, 0x006b68bULL,
    0x111a8cfULL, 0x0cd1cf4ULL, 0x02a7e7fULL, 0x1fd8f14ULL,
    0x035cbd2ULL, 0x1ec8afaULL, 0x04764deULL, 0x02f70c1ULL,
    0x15cb769ULL, 0x0044e15ULL, 0x10a61adULL, 0x0f690baULL,
    0x1881673ULL, 0x09d334bULL, 0x1a2e787ULL, 0x0c48488ULL,
    0x09cd3b8ULL, 0x1b88848ULL, 0x0edd9c8ULL, 0x19c22d8ULL,
    0x0e61604ULL, 0x026aaa4ULL, 0x0bb84c4ULL, 0x0afecbcULL,
    0x06aa332ULL, 0x1011682ULL, 0x1716ab2ULL, 0x09c78c2ULL,
    0x148296aULL, 0x0f3e94aULL, 0x1df2436ULL, 0x1372186ULL,
    0x118fcb6ULL, 0x0bc8d2eULL, 0x1d33b2eULL, 0x0c0253eULL,
    0x149135eULL, 0x1d7dadeULL, 0x04e35b1ULL, 0x13c96b1ULL,
    0x1a038f1ULL, 0x14452d1ULL, 0x0a5bfe9ULL, 0x163a635ULL,
    0x01fc335ULL, 0x1f7e885ULL, 0x1c890e5ULL, 0x089f6d5ULL,
    0x11fb79dULL, 0x079264dULL, 0x0c3ba7dULL, 0x1c2a023ULL,
    0x177c513ULL, 0x0a3ae43ULL, 0x16b4363ULL, 0x12b669bULL,
    0x19d7abbULL, 0x098572fULL, 0x0294dcfULL, 0x0a05d5eULL,
    0x194b11bULL, 0x14ce630ULL, 0x1309aa8ULL, 0x1032e32ULL,
    0x070c02aULL, 0x0350b05ULL, 0x0651943ULL, 0x06916d3ULL,
    0x08b96bfULL, 0x15a8920ULL, 0x00e7b30ULL, 0x07c55a0ULL,
    0x1edc680ULL, 0x1228990ULL, 0x1ca9690ULL, 0x185a460ULL,
    0x147bcc0ULL, 0x160abe0ULL, 0x055f1f0ULL, 0x13c2e38ULL,
    0x189b898ULL, 0x1c4d868ULL, 0x1b14b68ULL, 0x16372e8ULL,
    0x08d47c8ULL, 0x15f7ef8ULL, 0x00ef094ULL, 0x17ee244ULL,
};

constexpr std::array<uint64_t, kDict6x6_250Count> kDict6x6_250Masks = {
    0x06541bbc78ULL, 0x0891c5df70ULL, 0x0b357e09a8ULL, 0x07960cd893ULL,
    0x0a876be06bULL, 0x016707171bULL, 0x0af82d1642ULL, 0x0594f0a511ULL,
    0x0bf24abe0cULL, 0x03cd2cf43cULL, 0x0c72e3fba2ULL, 0x0ea4da1b12ULL,
    0x063f1aa08eULL, 0x0e0b5f3b61ULL, 0x06fc954eb1ULL, 0x07b3b91d45ULL,
    0x023978bf90ULL, 0x0f18bdb2a8ULL, 0x04708c500cULL, 0x0bf5f7e012ULL,
    0x06db88fb6aULL, 0x032e4c1166ULL, 0x081ed3176eULL, 0x0cf39bca59ULL,
    0x024021d395ULL, 0x009292ae63ULL, 0x0829114b83ULL, 0x0d4a1012e7ULL,
    0x012153f457ULL, 0x08deedc697ULL, 0x0f54a66c5fULL, 0x0bdeffda60ULL,
    0x06b4eb82a0ULL, 0x045624ef30ULL, 0x0d79c51cc8ULL, 0x02e7c915a8ULL,
    0x07977e825cULL, 0x00364788f2ULL, 0x004b6db0caULL, 0x02c75fd91aULL,
    0x0d05179026ULL, 0x08915eca06ULL, 0x05d9609a86ULL, 0x0deb1effd6ULL,
    0x0f2569b50eULL, 0x058ef621aeULL, 0x03f498a95eULL, 0x05506e9061ULL,
    0x0fc322b451ULL, 0x028d1ed7c9ULL, 0x02b215b119ULL, 0x013cd47b79ULL,
    0x01de0794a5ULL, 0x0faa1dc9adULL, 0x0f64271fedULL, 0x07a44a043dULL,
    0x0a6ee12203ULL, 0x09a424c323ULL, 0x0b1bd895a3ULL, 0x034d67ce73ULL,
    0x04e46530b3ULL, 0x0b22bac293ULL, 0x02cf017df3ULL, 0x0ee1a8bea7ULL,
    0x0971a163f7ULL, 0x04eecf7eefULL, 0x02a4fc2734ULL, 0x0cd2ff3bd4ULL,
    0x05bdbbe3ecULL, 0x0f072a4585ULL, 0x0add834195ULL, 0x010d92d81bULL,
    0x061f941ac0ULL, 0x03fa9023e0ULL, 0x0de86647f0ULL, 0x08226c1228ULL,
    0x0edffab508ULL, 0x0fcaa94148ULL, 0x03218c8768ULL, 0x00d6925e18ULL,
    0x0488611758ULL, 0x085075c898ULL, 0x0e85ade6d8ULL, 0x0d0fa93ba4ULL,
    0x06ef869114ULL, 0x0556282accULL, 0x0ef836838cULL, 0x066318d3ccULL,
    0x0f0927f37cULL, 0x0fc518a262ULL, 0x0e6d0e5d22ULL, 0x017c463982ULL,
    0x0852898b12ULL, 0x0b6f992f2aULL, 0x0c81395aeaULL, 0x034daac1aaULL,
    0x0f086eedeaULL, 0x027f6c2c3aULL, 0x07ee3f123aULL, 0x0402f7767aULL,
    0x0ff6dcc4faULL, 0x04c6542edaULL, 0x075cc5f0a6ULL, 0x033ae8cba6ULL,
    0x075a243956ULL, 0x0420cfa396ULL, 0x0572124b96ULL, 0x067b479e2eULL,
    0x0d57c4f34eULL, 0x02823b8deeULL, 0x0e84e0307eULL, 0x0e260e965eULL,
    0x0e0e1b4d1eULL, 0x029ea1a39eULL, 0x063f9af661ULL, 0x0afe4e6f41ULL,
    0x0282f472a1ULL, 0x02c9a18859ULL, 0x0e93068e39ULL, 0x01bf298bb9ULL,
    0x01c7487845ULL, 0x0341380e75ULL, 0x08398480b5ULL, 0x0779f8ac0dULL,
    0x02b01b526dULL, 0x02d28cecadULL, 0x0dc7e3557dULL, 0x0f3dbc16ddULL,
    0x0834ef4e63ULL, 0x0d5db2e783ULL, 0x0b9a77aad3ULL, 0x024eca05d3ULL,
    0x08f3f0900bULL, 0x02ab5c360bULL, 0x02ea048fcbULL, 0x0e58dcc767ULL,
    0x05257ccac7ULL, 0x028d716017ULL, 0x0e9a03e037ULL, 0x05bc01cf57ULL,
    0x011be4dc6fULL, 0x09ec19e0cfULL, 0x09d95dd27fULL, 0x0d61bea5d5ULL,
    0x0d5a468b03ULL, 0x0e75de73c8ULL, 0x0e86bf8172ULL, 0x004c6e076aULL,
    0x002a510e56ULL, 0x018519154eULL, 0x001f42ba81ULL, 0x0fabc332f3ULL,
    0x0261a6dd6bULL, 0x08c5c8cb37ULL, 0x0e04af84afULL, 0x0efba5f89fULL,
    0x0e5e2f2400ULL, 0x0411b21000ULL, 0x094f433c20ULL, 0x08840ade20ULL,
    0x0b83275e60ULL, 0x0c51695500ULL, 0x02971c8b20ULL, 0x05b01508a0ULL,
    0x0e000d0280ULL, 0x087739b980ULL, 0x0dc7ea0810ULL, 0x066de9d610ULL,
    0x05061d1770ULL, 0x0d9d6e36d0ULL, 0x0d319d3bf0ULL, 0x005cf353f0ULL,
    0x019bf92428ULL, 0x0bf804e028ULL, 0x0eab0890a8ULL, 0x0e0ceb3ac8ULL,
    0x06dd59e288ULL, 0x01c4959d38ULL, 0x066ee0bb38ULL, 0x0d243e74f8ULL,
    0x0ee2426698ULL, 0x02132bea98ULL, 0x020f2f15f8ULL, 0x01b76241d8ULL,
    0x07f08775d8ULL, 0x053c6d2544ULL, 0x0f4809fd44ULL, 0x002da834c4ULL,
    0x0366955aa4ULL, 0x0e95f5a5e4ULL, 0x0a42702fa4ULL, 0x07b3aa6614ULL,
    0x00707e4234ULL, 0x00bd3e9d54ULL, 0x0c4b876294ULL, 0x00821465b4ULL,
    0x065904dfd4ULL, 0x03d66b316cULL, 0x0e3eeee12cULL, 0x0021d7bb2cULL,
    0x08f6ef89ecULL, 0x0ae871445cULL, 0x0102bdc87cULL, 0x0453c2193cULL,
    0x09e8b91a9cULL, 0x0d775b2e9cULL, 0x08ce3db6fcULL, 0x030a03d6bcULL,
    0x0e92e4d59cULL, 0x07a4724062ULL, 0x03d05d4162ULL, 0x075ab39742ULL,
    0x0fcded9322ULL, 0x09782be302ULL, 0x07332d4b62ULL, 0x0d6aca98c2ULL,
    0x09bb674482ULL, 0x0d59a5cae2ULL, 0x01078f7872ULL, 0x0069035272ULL,
    0x0f6055fa72ULL, 0x0c294cb152ULL, 0x09cd29a892ULL, 0x0846dbb2b2ULL,
    0x081786e5d2ULL, 0x071bc12b92ULL, 0x036f70946aULL, 0x03ffab7ecaULL,
    0x05f5e5afaaULL, 0x0f2657abaaULL, 0x05b8d5d81aULL, 0x0bb6497d7aULL,
    0x0ad99f08faULL, 0x03a5fb78baULL, 0x040fb18efaULL, 0x01627887baULL,
    0x0e24ddcc06ULL, 0x087f581a26ULL, 0x06e5bb13c6ULL, 0x0bf1bc5b86ULL,
    0x05f5445c76ULL, 0x08eda08676ULL, 0x0317959156ULL, 0x0af244e956ULL,
    0x0801c348d6ULL, 0x0544d216d6ULL, 0x09ea8329f6ULL, 0x0b057f65b6ULL,
    0x0ea25357f6ULL, 0x00651cbc0eULL,
};

constexpr std::array<uint64_t, kDictAprilTag36h11Count>
    kDictAprilTag36h11Masks = {
        0x0d5d628584ULL, 0x0d97f18b49ULL, 0x0dd280910eULL, 0x0e479e9c98ULL,
        0x0ebcbca822ULL, 0x0f31dab3acULL, 0x0056a5d085ULL, 0x010652e1d4ULL,
        0x022b1dfeadULL, 0x0265ad0472ULL, 0x034fe91b86ULL, 0x03ff962cd5ULL,
        0x043a25329aULL, 0x0474b4385fULL, 0x04e9d243e9ULL, 0x05246149aeULL,
        0x05997f5538ULL, 0x0683bb6c4cULL, 0x06be4a7211ULL, 0x07e3158eeaULL,
        0x081da494afULL, 0x0858339a74ULL, 0x08cd51a5feULL, 0x09f21cc2d7ULL,
        0x0a2cabc89cULL, 0x0adc58d9ebULL, 0x0b16e7dfb0ULL, 0x0b8c05eb3aULL,
        0x0d25ef139dULL, 0x0d607e1962ULL, 0x0e4aba3076ULL, 0x02dde6a3daULL,
        0x043d40c678ULL, 0x05620be351ULL, 0x064c47fa65ULL, 0x0686d7002aULL,
        0x06c16605efULL, 0x06fbf50bb4ULL, 0x08d06d39dcULL, 0x09f53856b5ULL,
        0x0adf746dc9ULL, 0x0bc9b084ddULL, 0x0d290aa77bULL, 0x0d9e28b305ULL,
        0x0e4dd5c454ULL, 0x0fad2fe6f2ULL, 0x0181a8151aULL, 0x026be42c2eULL,
        0x02e10237b8ULL, 0x0405cd5491ULL, 0x07742eab1cULL, 0x085e6ac230ULL,
        0x08d388cdbaULL, 0x09f853ea93ULL, 0x0c41ea2445ULL, 0x0cf1973594ULL,
        0x014a34a333ULL, 0x031eacd15bULL, 0x06c79d2dabULL, 0x073cbb3935ULL,
        0x089c155bd3ULL, 0x08d6a46198ULL, 0x091133675dULL, 0x0a708d89fbULL,
        0x0ae5ab9585ULL, 0x0b9558a6d4ULL, 0x0b98743ab2ULL, 0x0d6cec68daULL,
        0x01506bcaefULL, 0x04becd217aULL, 0x04f95c273fULL, 0x0658b649ddULL,
        0x0a76c4b1b7ULL, 0x0ecf621f56ULL, 0x01c8a56a57ULL, 0x03628e92baULL,
        0x053706c0e2ULL, 0x05e6b3d231ULL, 0x07809cfa94ULL, 0x0e97eead6fULL,
        0x05af40604aULL, 0x07492988adULL, 0x0ed5994712ULL, 0x05eceaf9edULL,
        0x07c1632815ULL, 0x0c1a0095b4ULL, 0x0e9e25d52bULL, 0x03a6705419ULL,
        0x0a8333012fULL, 0x04ce5704d0ULL, 0x0508e60a95ULL, 0x0877476120ULL,
        0x0a864e950dULL, 0x0ea45cfce7ULL, 0x019da047e8ULL, 0x024d4d5937ULL,
        0x06e079cc9bULL, 0x099f2e11d7ULL, 0x033aa50429ULL, 0x0499ff26c7ULL,
};

std::span<const uint64_t> DictionaryMaskTable(ArucoDictionaryId dict) noexcept {
  switch (dict) {
    case ArucoDictionaryId::k4x4_50:
      return kDict4x4_50Masks;
    case ArucoDictionaryId::k5x5_100:
      return kDict5x5_100Masks;
    case ArucoDictionaryId::k6x6_250:
      return kDict6x6_250Masks;
    case ArucoDictionaryId::kAprilTag36h11:
      return kDictAprilTag36h11Masks;
  }
  return {};
}

// Packs `bits` rotated counter-clockwise by k * 90 degrees so that if `bits`
// equals a canonical marker rotated CW by k * 90 degrees, the returned mask
// equals the canonical marker's upright bitmask.
uint64_t PackUnrotatedMask(std::span<const uint8_t> bits, int n,
                           int rot_cw) noexcept {
  uint64_t mask = 0ULL;
  for (int r = 0; r < n; ++r) {
    for (int c = 0; c < n; ++c) {
      int src_r = r;
      int src_c = c;
      switch (rot_cw) {
        case 0:
          src_r = r;
          src_c = c;
          break;
        case 1:
          // CW 90°: S[r_s][c_s] = M[n - 1 - c_s][r_s] => M[r][c] = S[c][n - 1 - r]
          src_r = c;
          src_c = n - 1 - r;
          break;
        case 2:
          src_r = n - 1 - r;
          src_c = n - 1 - c;
          break;
        case 3:
          // CW 270°: S[r_s][c_s] = M[c_s][n - 1 - r_s] => M[r][c] = S[n - 1 - c][r]
          src_r = n - 1 - c;
          src_c = r;
          break;
        default:
          return 0ULL;
      }
      if (bits[static_cast<size_t>(src_r * n + src_c)] != 0u) {
        mask |= (1ULL << static_cast<unsigned>(r * n + c));
      }
    }
  }
  return mask;
}

}  // namespace

std::optional<ArucoDictionaryId> ParseArucoDictionaryId(
    std::string_view name) noexcept {
  if (name == "4x4_50") return ArucoDictionaryId::k4x4_50;
  if (name == "5x5_100") return ArucoDictionaryId::k5x5_100;
  if (name == "6x6_250") return ArucoDictionaryId::k6x6_250;
  if (name == "apriltag_36h11") return ArucoDictionaryId::kAprilTag36h11;
  return std::nullopt;
}

std::string_view ArucoDictionaryIdToString(ArucoDictionaryId dict) noexcept {
  switch (dict) {
    case ArucoDictionaryId::k4x4_50:
      return "4x4_50";
    case ArucoDictionaryId::k5x5_100:
      return "5x5_100";
    case ArucoDictionaryId::k6x6_250:
      return "6x6_250";
    case ArucoDictionaryId::kAprilTag36h11:
      return "apriltag_36h11";
  }
  return "";
}

ArucoDictionarySpec GetArucoDictionarySpec(ArucoDictionaryId dict) noexcept {
  switch (dict) {
    case ArucoDictionaryId::k4x4_50:
      return ArucoDictionarySpec{
          .id = dict,
          .name = "4x4_50",
          .marker_bits = kDict4x4Bits,
          .total_cells = kDict4x4Bits + 2 * kArucoBorderCells,
          .marker_count = kDict4x4_50Count,
          .max_correction_bits = kDict4x4_50MaxCorrectionBits,
      };
    case ArucoDictionaryId::k5x5_100:
      return ArucoDictionarySpec{
          .id = dict,
          .name = "5x5_100",
          .marker_bits = kDict5x5Bits,
          .total_cells = kDict5x5Bits + 2 * kArucoBorderCells,
          .marker_count = kDict5x5_100Count,
          .max_correction_bits = kDict5x5_100MaxCorrectionBits,
      };
    case ArucoDictionaryId::k6x6_250:
      return ArucoDictionarySpec{
          .id = dict,
          .name = "6x6_250",
          .marker_bits = kDict6x6Bits,
          .total_cells = kDict6x6Bits + 2 * kArucoBorderCells,
          .marker_count = kDict6x6_250Count,
          .max_correction_bits = kDict6x6_250MaxCorrectionBits,
      };
    case ArucoDictionaryId::kAprilTag36h11:
      return ArucoDictionarySpec{
          .id = dict,
          .name = "apriltag_36h11",
          .marker_bits = kDict6x6Bits,
          .total_cells = kDict6x6Bits + 2 * kArucoBorderCells,
          .marker_count = kDictAprilTag36h11Count,
          .max_correction_bits = kDictAprilTag36h11MaxCorrectionBits,
      };
  }
  return ArucoDictionarySpec{};
}

std::optional<std::vector<uint8_t>> GetArucoMarkerBits(
    ArucoDictionaryId dict, int32_t marker_id) {
  const ArucoDictionarySpec spec = GetArucoDictionarySpec(dict);
  const std::span<const uint64_t> table = DictionaryMaskTable(dict);
  if (spec.marker_bits <= 0 || marker_id < 0 ||
      static_cast<size_t>(marker_id) >= table.size()) {
    return std::nullopt;
  }

  const int total_bits = spec.marker_bits * spec.marker_bits;
  const uint64_t mask = table[static_cast<size_t>(marker_id)];
  std::vector<uint8_t> bits(static_cast<size_t>(total_bits), 0u);
  for (int i = 0; i < total_bits; ++i) {
    bits[static_cast<size_t>(i)] =
        static_cast<uint8_t>((mask >> static_cast<unsigned>(i)) & 1ULL);
  }
  return bits;
}

std::optional<std::vector<uint8_t>> RotateArucoBitsCw(
    std::span<const uint8_t> bits, int marker_bits, int quarter_turns) {
  if (marker_bits <= 0 ||
      bits.size() != static_cast<size_t>(marker_bits * marker_bits)) {
    return std::nullopt;
  }
  const int k = ((quarter_turns % kArucoRotationCount) + kArucoRotationCount) %
                kArucoRotationCount;
  std::vector<uint8_t> out(bits.size(), 0u);
  for (int r = 0; r < marker_bits; ++r) {
    for (int c = 0; c < marker_bits; ++c) {
      int dst_r = r;
      int dst_c = c;
      switch (k) {
        case 0:
          dst_r = r;
          dst_c = c;
          break;
        case 1:
          dst_r = c;
          dst_c = marker_bits - 1 - r;
          break;
        case 2:
          dst_r = marker_bits - 1 - r;
          dst_c = marker_bits - 1 - c;
          break;
        case 3:
          dst_r = marker_bits - 1 - c;
          dst_c = r;
          break;
        default:
          return std::nullopt;
      }
      out[static_cast<size_t>(dst_r * marker_bits + dst_c)] =
          bits[static_cast<size_t>(r * marker_bits + c)];
    }
  }
  return out;
}

bool DecodeArucoBits(ArucoDictionaryId dict, std::span<const uint8_t> bits,
                     int32_t* out_id, int* out_rotation, int* out_hamming,
                     int max_correction_override) noexcept {
  if (out_id == nullptr || out_rotation == nullptr) return false;

  const ArucoDictionarySpec spec = GetArucoDictionarySpec(dict);
  const std::span<const uint64_t> table = DictionaryMaskTable(dict);
  if (spec.marker_bits <= 0 || table.empty()) return false;

  const int n = spec.marker_bits;
  const size_t expected_bits = static_cast<size_t>(n * n);
  if (bits.size() != expected_bits) return false;

  // Fail closed on non-binary input values.
  for (const uint8_t v : bits) {
    if (v > 1u) return false;
  }

  const int max_corr = (max_correction_override >= 0)
                           ? max_correction_override
                           : spec.max_correction_bits;

  std::array<uint64_t, kArucoRotationCount> unrotated{};
  for (int rot = 0; rot < kArucoRotationCount; ++rot) {
    unrotated[static_cast<size_t>(rot)] = PackUnrotatedMask(bits, n, rot);
  }

  int best_dist = std::numeric_limits<int>::max();
  int second_best_dist = std::numeric_limits<int>::max();
  int32_t best_id = -1;
  int best_rot = 0;

  for (size_t id = 0; id < table.size(); ++id) {
    const uint64_t target = table[id];
    for (int rot = 0; rot < kArucoRotationCount; ++rot) {
      const int dist =
          std::popcount(unrotated[static_cast<size_t>(rot)] ^ target);
      if (dist < best_dist) {
        second_best_dist = best_dist;
        best_dist = dist;
        best_id = static_cast<int32_t>(id);
        best_rot = rot;
      } else if (dist < second_best_dist) {
        second_best_dist = dist;
      }
    }
  }

  if (best_id < 0 || best_dist > max_corr || best_dist == second_best_dist) {
    return false;
  }

  *out_id = best_id;
  *out_rotation = best_rot;
  if (out_hamming != nullptr) {
    *out_hamming = best_dist;
  }
  return true;
}

}  // namespace vision

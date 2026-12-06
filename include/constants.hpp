#pragma once

#include <array>
#include <cmath>
#include <string>

namespace outpost {

constexpr double kPi = 3.14159265358979323846;

// Video reference parameters (from local/readme.md)
constexpr double kReferenceFps = 119.997728;
constexpr int kReferenceFrameCount = 4210;
constexpr int kImageWidth = 1280;
constexpr int kImageHeight = 1024;

// Camera calibration parameters (from local/readme.md)
constexpr double kCameraFx = 1781.053454;
constexpr double kCameraFy = 1781.686873;
constexpr double kCameraCx = 510.5751561;
constexpr double kCameraCy = 472.9735763;
constexpr std::array<double, 5> kDistCoeffs = {
    -0.04420740074, -0.1081537096, -0.0006506219039, 0.0002357380215, 0.466737247
};

// Armor plate 3D geometry (width w = 0.135 m, height h = 0.056 m)
constexpr double kArmorWidthM = 0.135;
constexpr double kArmorHeightM = 0.056;

// Outpost three-plate geometry
constexpr double kOutpostRadiusM = 0.275;
constexpr double kAxialOffsetMinusM = -0.102;
constexpr double kAxialOffsetMiddleM = 0.0;
constexpr double kAxialOffsetPlusM = 0.102;
constexpr double kTwoPiOverThree = 2.0 * kPi / 3.0;

// Masked test frame range: [1200, 1260)
constexpr int kMaskedFrameStart = 1200;
constexpr int kMaskedFrameEnd = 1260;

// Initialization thresholds (from local/readme.md)
constexpr int kInitMinObsPerPlate = 10;
constexpr double kInitMinPhaseSpanRad = kPi / 2.0; // 90 deg
constexpr double kInitMinTimeSpanSec = 0.5;
constexpr double kMappingRmseRatioMax = 0.9;
constexpr double kAxisSignThreshold = 1e-6;
constexpr double kProjNormThreshold = 1e-6;

enum class PlateId {
    Minus = 0,
    Middle = 1,
    Plus = 2,
    Unknown = 3
};

inline std::string to_string(PlateId id) {
    switch (id) {
        case PlateId::Minus: return "minus";
        case PlateId::Middle: return "middle";
        case PlateId::Plus: return "plus";
        case PlateId::Unknown: return "unknown";
    }
    return "unknown";
}

inline double plate_axial_offset(PlateId id) {
    switch (id) {
        case PlateId::Minus: return kAxialOffsetMinusM;
        case PlateId::Middle: return kAxialOffsetMiddleM;
        case PlateId::Plus: return kAxialOffsetPlusM;
        case PlateId::Unknown: return 0.0;
    }
    return 0.0;
}

// phase_sign = +1 means delta(minus) = +2pi/3, delta(plus) = -2pi/3
// phase_sign = -1 means delta(minus) = -2pi/3, delta(plus) = +2pi/3
inline double plate_phase_delta(PlateId id, int phase_sign) {
    switch (id) {
        case PlateId::Minus: return static_cast<double>(phase_sign) * kTwoPiOverThree;
        case PlateId::Middle: return 0.0;
        case PlateId::Plus: return -static_cast<double>(phase_sign) * kTwoPiOverThree;
        case PlateId::Unknown: return 0.0;
    }
    return 0.0;
}

enum class StateStatus {
    Valid,
    Initializing,
    NoObservation,
    AssociationUncertain,
    Masked
};

inline std::string to_string(StateStatus status) {
    switch (status) {
        case StateStatus::Valid: return "valid";
        case StateStatus::Initializing: return "initializing";
        case StateStatus::NoObservation: return "no_observation";
        case StateStatus::AssociationUncertain: return "association_uncertain";
        case StateStatus::Masked: return "masked";
    }
    return "no_observation";
}

} // namespace outpost

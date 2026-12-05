// Thermal processing core: raw 16-bit frame in, display-ready BGR frame out.
// No UI code here, so the same library runs under the Qt app, the benchmark, and later on the Jetson.
#pragma once
#include <opencv2/core.hpp>
#include <string>
#include <vector>

namespace thermal {

// ---- bad pixel replacement (BPR) ---------------------------------------------------------------
// Same method as software/bench_bpr.py ("detect, 100 frames"): flag pixels more than k robust
// standard deviations from their 3x3 median on the temporal median of a stack, then replace each
// flagged pixel by the mean of its good 3x3 neighbours.
class BadPixelMap {
public:
    void detect(const std::vector<cv::Mat>& frames, double k = 3.0);  // CV_32F frames
    void apply(cv::Mat& frame) const;                                  // CV_32F, in place
    int count() const { return mask_.empty() ? 0 : cv::countNonZero(mask_); }
    bool empty() const { return mask_.empty(); }
private:
    cv::Mat mask_;  // CV_8U, 255 = bad
    struct Fix { int y, x, n = 0; float cnt = 0; int ny[9], nx[9]; };
    std::vector<Fix> fix_;
};

// ---- non-uniformity correction (NUC) -----------------------------------------------------------
// Adaptive LMS, ported from reference/NUC/algorithms/lmsSBNUC.py (Vera & Torres 2005).
// Works on frames normalised to roughly 0..1, like the Python code.
class AdaptiveLMS {
public:
    AdaptiveLMS(float K = 0.1f, float Mscale = 10.f, double sigma = 5.0, int varWindow = 5)
        : K_(K), M_(Mscale), sigma_(sigma), win_(varWindow) {}
    cv::Mat apply(const cv::Mat& Y);  // returns g*Y+o, then updates g and o
    void reset() { g_.release(); o_.release(); }
private:
    float K_, M_;
    double sigma_;
    int win_;
    cv::Mat g_, o_;
};

// Shutter (one-point) NUC: a closed shutter is a uniform scene, so whatever pattern it shows is
// per-pixel offset. corrected = Y - (S - mean(S)).
class ShutterNUC {
public:
    void calibrate(const std::vector<cv::Mat>& shutterFrames);  // CV_32F
    void apply(cv::Mat& frame) const;
    bool ready() const { return !offset_.empty(); }
private:
    cv::Mat offset_;
};

// ---- display side ------------------------------------------------------------------------------
enum class Nuc { None, AdaptiveLMS, Shutter };
enum class Polarity { WhiteHot, BlackHot };
enum class Equalize { None, Global, Clahe };
enum class Reticle { Off, Cross, Circle, CircleCross, Dot };

struct Settings {
    bool bpr = true;
    Nuc nuc = Nuc::AdaptiveLMS;
    float rawLo = 3200.f, rawHi = 4300.f;  // raw counts mapped to 0..1 for the LMS
    double agcClipPct = 0.5;               // percent clipped at each end when going to 8 bit
    double brightness = 0, contrast = 1;
    Equalize equalize = Equalize::None;
    bool edge = false;
    Polarity polarity = Polarity::WhiteHot;
    int colormap = -1;                     // -1 = grey, else a cv::COLORMAP_* value
    int zoom = 1;                          // 1, 2 or 4
    cv::Point2f center{-1, -1};            // zoom centre in frame pixels, -1 = frame centre
    Reticle reticle = Reticle::CircleCross;
    cv::Point boresight{0, 0};             // reticle offset from the screen centre, in pixels
    bool grid = false;
    int gridSize = 80;
    std::string text;
};

// Time spent in each step of the last frame, in milliseconds.
struct StepTimes { double bpr = 0, nuc = 0, agc = 0, enhance = 0, color = 0, zoom = 0, overlay = 0; double total() const; };

class Pipeline {
public:
    BadPixelMap bpm;
    AdaptiveLMS lms;
    ShutterNUC shutter;

    // raw: CV_16U frame. corrected: CV_32F after BPR+NUC, in raw counts (useful for recording).
    // Returns the BGR display frame.
    cv::Mat process(const cv::Mat& raw, const Settings& s, cv::Mat* corrected = nullptr);
    const StepTimes& times() const { return t_; }
private:
    StepTimes t_;
};

// Individual display steps, exposed for tests and the benchmark.
cv::Mat agc8(const cv::Mat& f32, double clipPct);
cv::Mat enhance(const cv::Mat& u8, const Settings& s);
cv::Mat colorize(const cv::Mat& u8, const Settings& s);
cv::Mat zoomView(const cv::Mat& bgr, const Settings& s);
void drawOverlay(cv::Mat& bgr, const Settings& s);

// Loads every 16-bit PNG/TIFF in a folder, sorted by name.
std::vector<std::string> listFrames(const std::string& folder);

}  // namespace thermal

#include "pipeline.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <filesystem>

namespace thermal {
namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

double median(const cv::Mat& m) {
    std::vector<float> v(m.begin<float>(), m.end<float>());
    auto mid = v.begin() + v.size() / 2;
    std::nth_element(v.begin(), mid, v.end());
    if (v.size() % 2) return *mid;
    return (*mid + *std::max_element(v.begin(), mid)) / 2.0;  // same as numpy for even sizes
}

}  // namespace

double StepTimes::total() const { return bpr + nuc + agc + enhance + color + zoom + overlay; }

// ---- BPR ---------------------------------------------------------------------------------------
void BadPixelMap::detect(const std::vector<cv::Mat>& frames, double k) {
    CV_Assert(!frames.empty());
    const int n = static_cast<int>(frames.size());
    cv::Mat med(frames[0].size(), CV_32F);
    std::vector<float> col(n);
    for (int y = 0; y < med.rows; ++y)
        for (int x = 0; x < med.cols; ++x) {
            for (int i = 0; i < n; ++i) col[i] = frames[i].at<float>(y, x);
            auto mid = col.begin() + n / 2;
            std::nth_element(col.begin(), mid, col.end());
            float m = *mid;
            if (n % 2 == 0) m = (m + *std::max_element(col.begin(), mid)) / 2.f;
            med.at<float>(y, x) = m;
        }
    cv::Mat m3, d;
    cv::medianBlur(med, m3, 3);
    d = med - m3;
    cv::Mat dev = cv::abs(d - median(d));
    const double thr = k * 1.4826 * median(dev) + 1e-9;
    mask_ = cv::abs(d) > thr;

    // Good 3x3 neighbours of each bad pixel, with the same border rule (reflect 101) and the same
    // weights as the filter2D version in Python: a mirrored neighbour can count twice.
    fix_.clear();
    for (int y = 0; y < mask_.rows; ++y)
        for (int x = 0; x < mask_.cols; ++x) {
            if (!mask_.at<uchar>(y, x)) continue;
            Fix b{y, x};
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx) {
                    const int yy = cv::borderInterpolate(y + dy, mask_.rows, cv::BORDER_REFLECT_101);
                    const int xx = cv::borderInterpolate(x + dx, mask_.cols, cv::BORDER_REFLECT_101);
                    if (!mask_.at<uchar>(yy, xx)) { b.ny[b.n] = yy; b.nx[b.n] = xx; ++b.n; }
                }
            b.cnt = static_cast<float>(b.n);
            fix_.push_back(b);
        }
}

void BadPixelMap::apply(cv::Mat& f) const {
    // Only the flagged pixels are touched; their good neighbours were listed once in detect().
    // compute every value from the unrepaired frame first, then write (a median can read a bad neighbour)
    thread_local std::vector<float> val;
    val.resize(fix_.size());
    for (size_t j = 0; j < fix_.size(); ++j) {
        const Fix& b = fix_[j];
        if (b.n == 0) {  // no good neighbour: 3x3 median, like the Python reference
            float v[9]; int k = 0;
            for (int dy = -1; dy <= 1; ++dy)
                for (int dx = -1; dx <= 1; ++dx)
                    v[k++] = f.at<float>(cv::borderInterpolate(b.y + dy, f.rows, cv::BORDER_REPLICATE),  // medianBlur's border
                                         cv::borderInterpolate(b.x + dx, f.cols, cv::BORDER_REPLICATE));
            std::nth_element(v, v + 4, v + 9);
            val[j] = v[4];
            continue;
        }
        float sum = 0;
        for (int i = 0; i < b.n; ++i) sum += f.at<float>(b.ny[i], b.nx[i]);
        val[j] = sum / b.cnt;
    }
    for (size_t j = 0; j < fix_.size(); ++j) f.at<float>(fix_[j].y, fix_[j].x) = val[j];
}

// ---- NUC ---------------------------------------------------------------------------------------
cv::Mat AdaptiveLMS::apply(const cv::Mat& Y) {
    if (g_.empty()) { g_ = cv::Mat::ones(Y.size(), CV_32F); o_ = cv::Mat::zeros(Y.size(), CV_32F); }
    // scipy gaussian_filter truncates at 4 sigma; mode "reflect" is OpenCV's BORDER_REFLECT
    const int r = static_cast<int>(4.0 * sigma_ + 0.5);
    cv::Mat B, mean, meanSq;
    cv::GaussianBlur(Y, B, {2 * r + 1, 2 * r + 1}, sigma_, sigma_, cv::BORDER_REFLECT);
    cv::blur(Y, mean, {win_, win_}, {-1, -1}, cv::BORDER_REFLECT);
    cv::blur(Y.mul(Y), meanSq, {win_, win_}, {-1, -1}, cv::BORDER_REFLECT);
    cv::Mat X(Y.size(), CV_32F);
    const float K = K_, M2 = M_ * M_;
    // one pass per row instead of ten whole-frame temporaries
    cv::parallel_for_(cv::Range(0, Y.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const float *py = Y.ptr<float>(y), *pb = B.ptr<float>(y), *pm = mean.ptr<float>(y), *ps = meanSq.ptr<float>(y);
            float *pg = g_.ptr<float>(y), *po = o_.ptr<float>(y), *px = X.ptr<float>(y);
            for (int x = 0; x < Y.cols; ++x) {
                const float var = std::max(ps[x] - pm[x] * pm[x], 0.f);
                const float epsE = K / (1 + M2 * var) * (px[x] = pg[x] * py[x] + po[x], px[x] - pb[x]);
                pg[x] -= epsE * py[x];
                po[x] -= epsE;
            }
        }
    });
    return X;
}

void ShutterNUC::calibrate(const std::vector<cv::Mat>& frames) {
    CV_Assert(!frames.empty());
    cv::Mat S = cv::Mat::zeros(frames[0].size(), CV_32F);
    for (const auto& f : frames) S += f;
    S /= static_cast<double>(frames.size());
    offset_ = S - cv::mean(S)[0];
}

void ShutterNUC::apply(cv::Mat& f) const {
    if (!offset_.empty()) f -= offset_;
}

// ---- display steps -----------------------------------------------------------------------------
cv::Mat agc8(const cv::Mat& f, double clipPct) {
    // percentile window from a 1024-bin histogram: cheap and stable from frame to frame
    double mn, mx;
    cv::minMaxLoc(f, &mn, &mx);
    if (mx <= mn) return cv::Mat::zeros(f.size(), CV_8U);
    const int bins = 1024;
    std::vector<int> h(bins, 0);
    const double sc = (bins - 1) / (mx - mn);
    for (int y = 0; y < f.rows; ++y) {
        const float* p = f.ptr<float>(y);
        for (int x = 0; x < f.cols; ++x) ++h[static_cast<int>((p[x] - mn) * sc)];
    }
    const long long clip = static_cast<long long>(f.total() * clipPct / 100.0);
    long long acc = 0;
    int lo = 0, hi = bins - 1;
    while (lo < bins - 1 && (acc += h[lo]) <= clip) ++lo;
    acc = 0;
    while (hi > lo && (acc += h[hi]) <= clip) --hi;
    const double vlo = mn + lo / sc, vhi = mn + (hi + 1) / sc;
    cv::Mat out;
    f.convertTo(out, CV_8U, 255.0 / (vhi - vlo), -vlo * 255.0 / (vhi - vlo));
    return out;
}

cv::Mat enhance(const cv::Mat& u8, const Settings& s) {
    cv::Mat out;
    u8.convertTo(out, CV_8U, s.contrast, 128 * (1 - s.contrast) + s.brightness);
    if (s.equalize == Equalize::Global) cv::equalizeHist(out, out);
    if (s.equalize == Equalize::Clahe) cv::createCLAHE(2.0, {8, 8})->apply(out, out);  // same as our FPGA CLAHE
    if (s.edge) {  // unsharp mask
        cv::Mat blur;
        cv::GaussianBlur(out, blur, {0, 0}, 1.0);
        cv::addWeighted(out, 2.5, blur, -1.5, 0, out);
    }
    if (s.polarity == Polarity::BlackHot) cv::bitwise_not(out, out);
    return out;
}

cv::Mat colorize(const cv::Mat& u8, const Settings& s) {
    cv::Mat out;
    if (s.colormap < 0) cv::cvtColor(u8, out, cv::COLOR_GRAY2BGR);
    else cv::applyColorMap(u8, out, s.colormap);
    return out;
}

cv::Mat zoomView(const cv::Mat& bgr, const Settings& s) {
    if (s.zoom <= 1) return bgr;
    const float w = bgr.cols / float(s.zoom), h = bgr.rows / float(s.zoom);
    cv::Point2f c = s.center.x < 0 ? cv::Point2f(bgr.cols / 2.f, bgr.rows / 2.f) : s.center;
    c.x = std::clamp(c.x, w / 2, bgr.cols - w / 2);
    c.y = std::clamp(c.y, h / 2, bgr.rows - h / 2);
    cv::Mat out;
    cv::resize(bgr(cv::Rect(cvRound(c.x - w / 2), cvRound(c.y - h / 2), cvRound(w), cvRound(h))), out, bgr.size(), 0, 0,
               cv::INTER_NEAREST);
    return out;
}

void drawOverlay(cv::Mat& img, const Settings& s) {
    if (s.grid && s.gridSize > 4) {
        for (int x = s.gridSize; x < img.cols; x += s.gridSize) cv::line(img, {x, 0}, {x, img.rows}, {200, 200, 200}, 1);
        for (int y = s.gridSize; y < img.rows; y += s.gridSize) cv::line(img, {0, y}, {img.cols, y}, {200, 200, 200}, 1);
    }
    const cv::Point c = cv::Point(img.cols / 2, img.rows / 2) + s.boresight;
    const cv::Scalar red(58, 69, 255);
    if (s.reticle == Reticle::Cross || s.reticle == Reticle::CircleCross)
        for (int sgn : {-1, 1}) {
            cv::line(img, c + cv::Point(sgn * 8, 0), c + cv::Point(sgn * 44, 0), red, 2);
            cv::line(img, c + cv::Point(0, sgn * 8), c + cv::Point(0, sgn * 44), red, 2);
        }
    if (s.reticle == Reticle::Circle || s.reticle == Reticle::CircleCross) cv::circle(img, c, 26, red, 2, cv::LINE_AA);
    if (s.reticle == Reticle::Dot) cv::circle(img, c, 4, red, cv::FILLED, cv::LINE_AA);
    if (!s.text.empty()) {
        const cv::Point at(10, img.rows - 14);
        cv::putText(img, s.text, at, cv::FONT_HERSHEY_SIMPLEX, 0.6, {0, 0, 0}, 4, cv::LINE_AA);
        cv::putText(img, s.text, at, cv::FONT_HERSHEY_SIMPLEX, 0.6, {255, 255, 255}, 1, cv::LINE_AA);
    }
}

// ---- whole chain -------------------------------------------------------------------------------
cv::Mat Pipeline::process(const cv::Mat& raw, const Settings& s, cv::Mat* corrected) {
    CV_Assert(raw.type() == CV_16U);
    auto t = Clock::now();
    cv::Mat f;
    raw.convertTo(f, CV_32F);
    if (s.bpr) bpm.apply(f);
    t_.bpr = msSince(t);

    t = Clock::now();
    if (s.nuc == Nuc::Shutter) shutter.apply(f);
    if (s.nuc == Nuc::AdaptiveLMS) {
        const float span = s.rawHi - s.rawLo;
        cv::Mat y = (f - s.rawLo) / span;
        f = lms.apply(y) * span + s.rawLo;
    }
    t_.nuc = msSince(t);
    if (corrected) *corrected = f;

    t = Clock::now();
    cv::Mat u8 = agc8(f, s.agcClipPct);
    t_.agc = msSince(t);
    t = Clock::now();
    u8 = enhance(u8, s);
    t_.enhance = msSince(t);
    t = Clock::now();
    cv::Mat bgr = colorize(u8, s);
    t_.color = msSince(t);
    t = Clock::now();
    bgr = zoomView(bgr, s);
    t_.zoom = msSince(t);
    t = Clock::now();
    drawOverlay(bgr, s);
    t_.overlay = msSince(t);
    return bgr;
}

std::vector<std::string> listFrames(const std::string& folder) {
    std::vector<std::string> out;
    for (const auto& e : std::filesystem::recursive_directory_iterator(folder)) {
        auto ext = e.path().extension().string();
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
        if (e.is_regular_file() && (ext == ".png" || ext == ".tif" || ext == ".tiff")) out.push_back(e.path().string());
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace thermal

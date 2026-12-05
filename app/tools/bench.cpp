// Runs the processing core on a recorded clip and prints the time of each step.
// usage: thermal_bench <frame folder> [frames=121] [out folder]
// Frames are cropped from 640x512 to 640x480 (the ERNEST 6 size), rows 16..495, like the Python tests.
#include "pipeline.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdio>
#include <fstream>
#include <string>

using namespace thermal;

static void saveFloat(const std::string& path, const cv::Mat& m) {
    std::ofstream f(path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(m.ptr<float>()), m.total() * sizeof(float));
}

static void run(const char* name, Pipeline& p, const std::vector<cv::Mat>& raw, const Settings& s, const std::string& out) {
    p.lms.reset();
    StepTimes sum;
    int n = 0;
    for (size_t i = 0; i < raw.size(); ++i) {
        cv::Mat cor;
        cv::Mat view = p.process(raw[i], s, &cor);
        if (i >= 10) {  // skip warm-up frames
            const auto& t = p.times();
            sum.bpr += t.bpr; sum.nuc += t.nuc; sum.agc += t.agc; sum.enhance += t.enhance;
            sum.color += t.color; sum.zoom += t.zoom; sum.overlay += t.overlay; ++n;
        }
        if (!out.empty() && i == 100) {
            saveFloat(out + "/" + name + "_corrected_100.f32", cor);
            cv::imwrite(out + "/" + name + "_view_100.png", view);
        }
    }
    auto avg = [n](double v) { return v / n; };
    std::printf("%-14s bpr %5.2f  nuc %5.2f  agc %5.2f  enhance %5.2f  color %5.2f  zoom %5.2f  overlay %5.2f  | total %5.2f ms  (%d frames)\n",
                name, avg(sum.bpr), avg(sum.nuc), avg(sum.agc), avg(sum.enhance), avg(sum.color), avg(sum.zoom),
                avg(sum.overlay), avg(sum.total()), n);
}

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <frame folder> [frames] [out folder]\n", argv[0]); return 1; }
    const size_t want = argc > 2 ? std::stoul(argv[2]) : 121;
    const std::string out = argc > 3 ? argv[3] : "";

    std::vector<cv::Mat> raw;
    for (const auto& path : listFrames(argv[1])) {
        if (raw.size() == want) break;
        cv::Mat f = cv::imread(path, cv::IMREAD_UNCHANGED);
        if (f.type() != CV_16U) { std::fprintf(stderr, "not a 16-bit frame: %s\n", path.c_str()); return 1; }
        if (f.rows == 512) f = f.rowRange(16, 496).clone();
        raw.push_back(f);
    }
    if (raw.size() < 101) { std::fprintf(stderr, "need at least 101 frames, found %zu\n", raw.size()); return 1; }
    std::printf("%zu frames of %dx%d, OpenCV %s, %d threads\n", raw.size(), raw[0].cols, raw[0].rows, CV_VERSION,
                cv::getNumThreads());

    Pipeline p;
    std::vector<cv::Mat> cal;
    for (int i = 0; i < 100; ++i) { cv::Mat f; raw[i].convertTo(f, CV_32F); cal.push_back(f); }
    p.bpm.detect(cal, 10.0);  // 10 sigma on the real clip, as in software/bench_bpr.py
    std::printf("bad pixels flagged at 10 sigma: %d\n", p.bpm.count());

    Settings plain;  // BPR + adaptive LMS + AGC, grey, reticle
    run("lms_basic", p, raw, plain, out);

    Settings heavy = plain;  // everything switched on
    heavy.equalize = Equalize::Clahe; heavy.edge = true; heavy.colormap = cv::COLORMAP_INFERNO;
    heavy.zoom = 2; heavy.grid = true; heavy.text = "CAM-1";
    run("lms_all_on", p, raw, heavy, out);

    Settings none = plain;  // no NUC: the cost of the display steps alone
    none.nuc = Nuc::None;
    run("raw_display", p, raw, none, out);
    return 0;
}

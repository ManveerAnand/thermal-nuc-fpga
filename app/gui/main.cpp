// Thermal viewer: plays a folder of raw 16-bit frames through thermal_core and shows the result.
// Layout follows the plan's wireframe: video in the middle, controls on the right, log below.
#include "pipeline.h"

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <QApplication>
#include <QCheckBox>
#include <QComboBox>
#include <QDateTime>
#include <QDir>
#include <QFileDialog>
#include <QFormLayout>
#include <QHBoxLayout>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QMouseEvent>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QScrollArea>
#include <QSlider>
#include <QSpinBox>
#include <QSplitter>
#include <QStatusBar>
#include <QTimer>
#include <QToolBar>

#include <chrono>

using namespace thermal;

namespace {

QImage toQImage(const cv::Mat& bgr) {
    return QImage(bgr.data, bgr.cols, bgr.rows, static_cast<int>(bgr.step), QImage::Format_BGR888).copy();
}

cv::Mat loadFrame(const std::string& path) {
    cv::Mat f = cv::imread(path, cv::IMREAD_UNCHANGED);
    if (f.empty() || f.type() != CV_16U) return {};
    // shortcut: BU-TIV clips are 640x512, cut to the ERNEST 6 size; drop when the camera feed comes in
    if (f.rows == 512) f = f.rowRange(16, 496).clone();
    return f;
}

// Video label that reports clicks in frame pixels (used to pick the zoom centre).
class VideoLabel : public QLabel {
public:
    std::function<void(QPointF)> onClick;
    QSize frameSize{640, 480};
protected:
    void mousePressEvent(QMouseEvent* e) override {
        const QPixmap pm = pixmap();
        if (pm.isNull() || !onClick) return;
        const QSize shown = pm.size().scaled(size(), Qt::KeepAspectRatio);
        const QPointF off((width() - shown.width()) / 2.0, (height() - shown.height()) / 2.0);
        const QPointF p = (e->position() - off);
        if (p.x() < 0 || p.y() < 0 || p.x() >= shown.width() || p.y() >= shown.height()) return;
        // the pixmap may hold two frames side by side; clicks map onto the corrected (right) one
        const double sx = double(pm.width()) / shown.width(), sy = double(pm.height()) / shown.height();
        double x = p.x() * sx, y = p.y() * sy;
        if (pm.width() > frameSize.width()) x -= pm.width() - frameSize.width();
        if (x >= 0) onClick({x, y});
    }
};

class Viewer : public QMainWindow {
public:
    Viewer() {
        setWindowTitle("Thermal viewer");
        resize(1280, 780);

        // ---- toolbar
        auto* tb = addToolBar("Main");
        tb->setMovable(false);
        tb->addAction("Open folder…", [this] { openFolder(); });
        playAct_ = tb->addAction("Play", [this] { togglePlay(); });
        tb->addAction("Step", [this] { if (!playing_) nextFrame(); });
        tb->addAction("Restart", [this] { idx_ = 0; p_.lms.reset(); if (!playing_) nextFrame(); });
        tb->addSeparator();
        tb->addAction("Snapshot", [this] { snapshot(); });
        auto* shutterAct = tb->addAction("Shutter NUC");
        shutterAct->setEnabled(false);
        shutterAct->setToolTip("Needs the camera's shutter; not available on a recorded clip");

        // ---- video + log
        video_ = new VideoLabel;
        video_->setAlignment(Qt::AlignCenter);
        video_->setMinimumSize(640, 480);
        video_->setStyleSheet("background:#111;");
        video_->setScaledContents(false);
        video_->onClick = [this](QPointF p) {
            s_.center = {float(p.x()), float(p.y())};
            log(QString("Zoom centre set to %1, %2").arg(int(p.x())).arg(int(p.y())));
            if (!playing_) redraw();
        };
        log_ = new QPlainTextEdit;
        log_->setReadOnly(true);
        log_->setMaximumBlockCount(500);
        auto* left = new QSplitter(Qt::Vertical);
        left->addWidget(video_);
        left->addWidget(log_);
        left->setStretchFactor(0, 5);
        left->setStretchFactor(1, 1);

        // ---- controls
        auto* panel = new QWidget;
        auto* form = new QFormLayout(panel);
        auto combo = [&](const QString& label, QStringList items, int cur, auto onChange) {
            auto* c = new QComboBox;
            c->addItems(items);
            c->setCurrentIndex(cur);
            connect(c, &QComboBox::currentIndexChanged, this, [this, onChange](int i) { onChange(i); changed(); });
            form->addRow(label, c);
            return c;
        };
        auto check = [&](const QString& label, bool on, auto onChange) {
            auto* c = new QCheckBox(label);
            c->setChecked(on);
            connect(c, &QCheckBox::toggled, this, [this, onChange](bool v) { onChange(v); changed(); });
            form->addRow(c);
            return c;
        };
        auto slider = [&](const QString& label, int lo, int hi, int v, auto onChange) {
            auto* sl = new QSlider(Qt::Horizontal);
            sl->setRange(lo, hi);
            sl->setValue(v);
            connect(sl, &QSlider::valueChanged, this, [this, onChange](int x) { onChange(x); changed(); });
            form->addRow(label, sl);
            return sl;
        };

        check("Bad pixel replacement", s_.bpr, [this](bool v) { s_.bpr = v; });
        combo("Algorithm (NUC)", {"None", "Adaptive LMS"}, 1, [this](int i) {
            s_.nuc = i ? Nuc::AdaptiveLMS : Nuc::None;
            p_.lms.reset();
        });
        check("Compare (raw | corrected)", compare_, [this](bool v) { compare_ = v; });
        combo("Polarity", {"White hot", "Black hot"}, 0,
              [this](int i) { s_.polarity = i ? Polarity::BlackHot : Polarity::WhiteHot; });
        const QStringList maps{"Grey", "Inferno", "Jet", "Hot", "Bone", "Turbo", "Plasma"};
        combo("Colour mapping", maps, 0, [this](int i) {
            static const int ids[] = {-1, cv::COLORMAP_INFERNO, cv::COLORMAP_JET, cv::COLORMAP_HOT,
                                      cv::COLORMAP_BONE, cv::COLORMAP_TURBO, cv::COLORMAP_PLASMA};
            s_.colormap = ids[i];
        });
        combo("Zoom", {"1×", "2×", "4×"}, 0, [this](int i) { s_.zoom = 1 << i; });
        form->addRow(new QLabel("<small>Click the image to move the zoom centre.</small>"));
        slider("Brightness", -100, 100, 0, [this](int v) { s_.brightness = v; });
        slider("Contrast", 25, 300, 100, [this](int v) { s_.contrast = v / 100.0; });
        combo("Histogram equalization", {"Off", "Global", "CLAHE"}, 0,
              [this](int i) { s_.equalize = static_cast<Equalize>(i); });
        check("Edge enhancement", s_.edge, [this](bool v) { s_.edge = v; });
        combo("Reticle style", {"Off", "Cross", "Circle", "Circle + cross", "Dot"}, 3,
              [this](int i) { s_.reticle = static_cast<Reticle>(i); });
        auto* bx = new QSpinBox;
        auto* by = new QSpinBox;
        for (auto* b : {bx, by}) {
            b->setRange(-200, 200);
            connect(b, &QSpinBox::valueChanged, this, [this, bx, by] { s_.boresight = {bx->value(), by->value()}; changed(); });
        }
        auto* bw = new QWidget;
        auto* bl = new QHBoxLayout(bw);
        bl->setContentsMargins(0, 0, 0, 0);
        bl->addWidget(new QLabel("x"));
        bl->addWidget(bx);
        bl->addWidget(new QLabel("y"));
        bl->addWidget(by);
        form->addRow("Boresight offset (px)", bw);
        auto* text = new QLineEdit;
        connect(text, &QLineEdit::textChanged, this, [this](const QString& t) { userText_ = t.toStdString(); changed(); });
        form->addRow("Text", text);
        check("Frame no., time, FPS on image", osd_, [this](bool v) { osd_ = v; });
        check("Grid", s_.grid, [this](bool v) { s_.grid = v; });
        auto* gs = new QSpinBox;
        gs->setRange(20, 240);
        gs->setValue(s_.gridSize);
        connect(gs, &QSpinBox::valueChanged, this, [this](int v) { s_.gridSize = v; changed(); });
        form->addRow("Grid size", gs);
        auto* fps = new QSpinBox;
        fps->setRange(1, 60);
        fps->setValue(30);
        fps->setSuffix(" fps");
        connect(fps, &QSpinBox::valueChanged, this, [this](int v) { timer_.setInterval(1000 / v); });
        form->addRow("Playback speed", fps);

        auto* scroll = new QScrollArea;
        scroll->setWidget(panel);
        scroll->setWidgetResizable(true);
        scroll->setMinimumWidth(330);

        auto* split = new QSplitter;
        split->addWidget(left);
        split->addWidget(scroll);
        split->setStretchFactor(0, 1);
        setCentralWidget(split);

        timesLabel_ = new QLabel;
        statusBar()->addPermanentWidget(timesLabel_);

        timer_.setInterval(1000 / 30);
        connect(&timer_, &QTimer::timeout, this, [this] { nextFrame(); });
    }

    void openFolder(QString dir = {}) {
        if (dir.isEmpty()) dir = QFileDialog::getExistingDirectory(this, "Folder of raw 16-bit frames");
        if (dir.isEmpty()) return;
        try {
            files_ = listFrames(QDir::toNativeSeparators(dir).toStdString());
        } catch (const std::exception& e) {
            log(QString("Could not read %1: %2").arg(dir, e.what()));
            return;
        }
        if (files_.empty()) { log("No PNG/TIFF frames in " + dir); return; }

        // BPR map from the temporal median of the first 100 frames, as in the benchmark
        std::vector<cv::Mat> cal;
        for (size_t i = 0; i < files_.size() && cal.size() < 100; ++i) {
            cv::Mat f = loadFrame(files_[i]);
            if (f.empty()) { log(QString("Not a 16-bit frame: %1").arg(files_[i].c_str())); return; }
            f.convertTo(f, CV_32F);
            cal.push_back(f);
        }
        p_.bpm.detect(cal, 10.0);
        p_.lms.reset();
        idx_ = 0;
        video_->frameSize = {cal[0].cols, cal[0].rows};
        log(QString("Opened %1: %2 frames, %3 bad pixels flagged (10σ, from %4 frames)")
                .arg(dir).arg(files_.size()).arg(p_.bpm.count()).arg(cal.size()));
        if (cal.size() < 100) log("Fewer than 100 frames, so the bad pixel map is less reliable.");
        nextFrame();
    }

private:
    void log(const QString& msg) { log_->appendPlainText(QTime::currentTime().toString("HH:mm:ss  ") + msg); }

    void togglePlay() {
        if (files_.empty()) { log("Open a folder first."); return; }
        playing_ = !playing_;
        playAct_->setText(playing_ ? "Pause" : "Play");
        playing_ ? timer_.start() : timer_.stop();
    }

    void changed() { if (!playing_) redraw(); }

    void nextFrame() {
        if (files_.empty()) return;
        if (idx_ >= files_.size()) { idx_ = 0; p_.lms.reset(); log("Clip restarted (LMS reset)."); }
        raw_ = loadFrame(files_[idx_]);
        if (raw_.empty()) { log(QString("Skipped unreadable frame %1").arg(files_[idx_].c_str())); ++idx_; return; }
        ++idx_;
        const auto now = std::chrono::steady_clock::now();
        if (last_.time_since_epoch().count()) {
            const double dt = std::chrono::duration<double>(now - last_).count();
            fps_ = fps_ ? 0.9 * fps_ + 0.1 / dt : 1 / dt;
        }
        last_ = now;
        render(true);
    }

    // Re-show the current frame after a setting change without advancing the LMS.
    void redraw() { if (!raw_.empty()) render(false); }

    void render(bool advance) {
        Settings s = s_;
        s.text = userText_;
        if (osd_) {
            const QString o = QString("#%1  %2  %3 fps").arg(idx_).arg(QTime::currentTime().toString("HH:mm:ss"))
                                  .arg(fps_, 0, 'f', 1);
            s.text = (s.text.empty() ? "" : s.text + "  ") + o.toStdString();
        }
        cv::Mat view;
        if (advance || s.nuc != Nuc::AdaptiveLMS) {
            view = p_.process(raw_, s, &lastCorr_);
        } else {
            // the LMS keeps state, so redraw from the last corrected frame instead of running it again
            cv::Mat u8 = enhance(agc8(lastCorr_, s.agcClipPct), s);
            view = zoomView(colorize(u8, s), s);
            drawOverlay(view, s);
        }
        if (compare_) {
            cv::Mat r;
            raw_.convertTo(r, CV_32F);
            Settings plain;
            plain.polarity = s.polarity;
            plain.colormap = s.colormap;
            cv::Mat left = colorize(enhance(agc8(r, plain.agcClipPct), plain), plain);
            cv::putText(left, "RAW", {10, 24}, cv::FONT_HERSHEY_SIMPLEX, 0.7, {0, 255, 255}, 2, cv::LINE_AA);
            cv::hconcat(left, view, view);
        }
        video_->setPixmap(QPixmap::fromImage(toQImage(view)).scaled(video_->size(), Qt::KeepAspectRatio,
                                                                     Qt::FastTransformation));
        lastView_ = view;
        const auto& t = p_.times();
        timesLabel_->setText(QString("frame %1/%2   BPR %3  NUC %4  AGC %5  enh %6  col %7  zoom %8  ovl %9  = %10 ms")
                                 .arg(idx_).arg(files_.size())
                                 .arg(t.bpr, 0, 'f', 1).arg(t.nuc, 0, 'f', 1).arg(t.agc, 0, 'f', 1)
                                 .arg(t.enhance, 0, 'f', 1).arg(t.color, 0, 'f', 1).arg(t.zoom, 0, 'f', 1)
                                 .arg(t.overlay, 0, 'f', 1).arg(t.total(), 0, 'f', 1));
    }

    void snapshot() {
        if (lastView_.empty()) { log("Nothing to save yet."); return; }
        const QString dir = QFileDialog::getExistingDirectory(this, "Save snapshot to");
        if (dir.isEmpty()) return;
        const QString base = dir + "/snap_" + QDateTime::currentDateTime().toString("yyyyMMdd_HHmmss");
        cv::Mat corr16;
        lastCorr_.convertTo(corr16, CV_16U);  // corrected frame in raw counts, like the input
        const bool ok = cv::imwrite((base + "_view.png").toStdString(), lastView_) &&
                        cv::imwrite((base + "_raw.png").toStdString(), raw_) &&
                        cv::imwrite((base + "_corrected.png").toStdString(), corr16);
        log(ok ? "Saved " + base + "_{view,raw,corrected}.png" : "Could not save to " + dir);
    }

    Pipeline p_;
    Settings s_;
    std::string userText_;
    bool compare_ = false, osd_ = true, playing_ = false;
    std::vector<std::string> files_;
    size_t idx_ = 0;
    cv::Mat raw_, lastCorr_, lastView_;
    double fps_ = 0;
    std::chrono::steady_clock::time_point last_{};
    QTimer timer_;
    VideoLabel* video_;
    QPlainTextEdit* log_;
    QLabel* timesLabel_;
    QAction* playAct_;
};

}  // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    Viewer w;
    w.show();
    if (argc > 1) w.openFolder(QString::fromLocal8Bit(argv[1]));  // optional: folder to open at start
    return app.exec();
}

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// macOS application: the webcam gives the position of the eyes, and the screen
// shows the room as it looks from there. The camera images stay on this computer:
// they are used for the face points of one frame and then dropped.
#import <AVFoundation/AVFoundation.h>
#import <Cocoa/Cocoa.h>
#import <QuartzCore/QuartzCore.h>
#import <Vision/Vision.h>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

#include "head_pose.hpp"
#include "scene.hpp"

using namespace window3d;

namespace {

enum class Source { CAMERA, MOUSE, AUTO };

// State shared by the camera queue, the drawing thread and the main thread.
struct Shared {
    std::mutex m;
    SmoothPoint head;            // eyes in the frame of the camera (see CameraMount)
    D3 raw{0, 0, 600};       // last position of the eyes in the camera frame, z = distance
    bool seen = false;
    double seen_time = -1e9;
    double track_ms = 0;
    int faces = 0;
    // Calibration.
    CameraMount mount;           // the key C sets its angles
    double wide = 70;            // horizontal field of view of the camera, degrees
    double lead = 0.045;         // prediction, seconds
    Room room;
    int max_width = 1920;
    V3 mouse{0, 0, 600};
    std::string camera = "no camera";
    std::string note;
};

Shared g;
std::atomic<Source> g_source{Source::CAMERA};
std::atomic<bool> g_quit{false}, g_pause{false}, g_hud{true};

using Img = std::array<double, 2>;

// Six points of the face, plus the point between the pupils, from the Vision landmarks.
bool face_points(VNFaceLandmarks2D* l, CGSize size, double focal, std::array<Img, FaceModel::COUNT>& out, Img& eyes) {
    if (!l.leftEye || !l.rightEye || !l.outerLips || !l.noseCrest || !l.faceContour) return false;
    auto points = [&](VNFaceLandmarkRegion2D* r) {
        std::vector<Img> v;
        const CGPoint* p = [r pointsInImageOfSize:size];
        for (NSUInteger i = 0; i < r.pointCount; ++i)
            v.push_back({(p[i].x - 0.5 * size.width) / focal, (p[i].y - 0.5 * size.height) / focal});
        return v;
    };
    auto mean = [](const std::vector<Img>& v) {
        Img m{0, 0};
        for (const Img& p : v) m[0] += p[0] / static_cast<double>(v.size()), m[1] += p[1] / static_cast<double>(v.size());
        return m;
    };
    auto a = points(l.leftEye), b = points(l.rightEye);
    const auto lips = points(l.outerLips), nose = points(l.noseCrest), jaw = points(l.faceContour);
    if (a.size() < 3 || b.size() < 3 || lips.size() < 4 || nose.empty() || jaw.size() < 5) return false;
    Img ma = mean(a), mb = mean(b);
    if (ma[0] > mb[0]) std::swap(a, b), std::swap(ma, mb);
    const double len = std::hypot(mb[0] - ma[0], mb[1] - ma[1]);
    if (!(len > 0)) return false;
    const Img ex{(mb[0] - ma[0]) / len, (mb[1] - ma[1]) / len};  // along the eyes
    auto extreme = [&](const std::vector<Img>& v, double cx, double cy) {
        Img best = v[0];
        for (const Img& p : v)
            if (cx * p[0] + cy * p[1] > cx * best[0] + cy * best[1]) best = p;
        return best;
    };
    out[FaceModel::EYE_L] = extreme(a, -ex[0], -ex[1]);
    out[FaceModel::EYE_R] = extreme(b, ex[0], ex[1]);
    out[FaceModel::MOUTH_L] = extreme(lips, -ex[0], -ex[1]);
    out[FaceModel::MOUTH_R] = extreme(lips, ex[0], ex[1]);
    // The crest goes down to the tip with four points; two more follow on the sides.
    out[FaceModel::NOSE] = nose[std::min<std::size_t>(3, nose.size() - 1)];
    out[FaceModel::CHIN] = extreme(jaw, ex[1], -ex[0]);
    if (l.leftPupil && l.rightPupil && l.leftPupil.pointCount && l.rightPupil.pointCount) {
        const Img p = mean(points(l.leftPupil)), q = mean(points(l.rightPupil));
        eyes = {0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1])};
    } else {
        eyes = {0.5 * (ma[0] + mb[0]), 0.5 * (ma[1] + mb[1])};
    }
    return true;
}

}  // namespace

@interface HeadCamera : NSObject <AVCaptureVideoDataOutputSampleBufferDelegate>
- (void)start;
- (void)nextCamera;
- (void)stop;
@end

@implementation HeadCamera {
    AVCaptureSession* _session;
    dispatch_queue_t _queue;
    VNSequenceRequestHandler* _vision;
    NSArray<AVCaptureDevice*>* _devices;
    NSUInteger _current;
    PoseSolver _solver;
    FaceModel _face;
}

- (void)start {
    [AVCaptureDevice requestAccessForMediaType:AVMediaTypeVideo
                             completionHandler:^(BOOL granted) {
                               dispatch_async(dispatch_get_main_queue(), ^{
                                 if (granted) {
                                     [self openCamera];
                                 } else {
                                     g_source = Source::MOUSE;
                                     std::lock_guard<std::mutex> l(g.m);
                                     g.note = "camera access denied: move the mouse instead";
                                 }
                               });
                             }];
}

- (void)openCamera {
    if (!_queue) {
        _queue = dispatch_queue_create("dev.polypp.window3d.camera", DISPATCH_QUEUE_SERIAL);
        _vision = [[VNSequenceRequestHandler alloc] init];
        AVCaptureDeviceDiscoverySession* d = [AVCaptureDeviceDiscoverySession
            discoverySessionWithDeviceTypes:@[ AVCaptureDeviceTypeExternal, AVCaptureDeviceTypeBuiltInWideAngleCamera ]
                                  mediaType:AVMediaTypeVideo
                                   position:AVCaptureDevicePositionUnspecified];
        _devices = d.devices;
    }
    if (!_devices.count) {
        g_source = Source::MOUSE;
        std::lock_guard<std::mutex> l(g.m);
        g.note = "no camera found: move the mouse instead";
        return;
    }
    AVCaptureDevice* dev = _devices[_current % _devices.count];
    [_session stopRunning];
    _session = [[AVCaptureSession alloc] init];
    NSError* error = nil;
    AVCaptureDeviceInput* in = [AVCaptureDeviceInput deviceInputWithDevice:dev error:&error];
    if (!in || ![_session canAddInput:in]) {
        std::lock_guard<std::mutex> l(g.m);
        g.note = "cannot open the camera";
        return;
    }
    [_session beginConfiguration];
    if ([_session canSetSessionPreset:AVCaptureSessionPreset1280x720]) _session.sessionPreset = AVCaptureSessionPreset1280x720;
    [_session addInput:in];
    AVCaptureVideoDataOutput* out = [[AVCaptureVideoDataOutput alloc] init];
    out.videoSettings = @{(id)kCVPixelBufferPixelFormatTypeKey : @(kCVPixelFormatType_420YpCbCr8BiPlanarFullRange)};
    out.alwaysDiscardsLateVideoFrames = YES;
    [out setSampleBufferDelegate:self queue:_queue];
    if ([_session canAddOutput:out]) [_session addOutput:out];
    AVCaptureConnection* c = [out connectionWithMediaType:AVMediaTypeVideo];
    if (c.supportsVideoMirroring) {
        c.automaticallyAdjustsVideoMirroring = NO;
        c.videoMirrored = NO;
    }
    [_session commitConfiguration];
    {
        std::lock_guard<std::mutex> l(g.m);
        g.camera = dev.localizedName.UTF8String;
        g.head.reset();
        g.note.clear();
        // macOS does not give the field of view: a table for known cameras, else a common value.
        NSString* key = [@"wide " stringByAppendingString:dev.localizedName];
        const double saved = [NSUserDefaults.standardUserDefaults doubleForKey:key];
        g.wide = saved > 20 ? saved : [dev.localizedName containsString:@"C930"] ? 82 : 66;
    }
    AVCaptureSession* s = _session;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{ [s startRunning]; });
}

- (void)nextCamera {
    ++_current;
    if (_queue) [self openCamera];
}

- (void)stop {
    [_session stopRunning];
}

- (void)captureOutput:(AVCaptureOutput*)output
    didOutputSampleBuffer:(CMSampleBufferRef)sample
           fromConnection:(AVCaptureConnection*)connection {
    (void)output, (void)connection;
    CVPixelBufferRef px = CMSampleBufferGetImageBuffer(sample);
    if (!px) return;
    const double start = CACurrentMediaTime();
    double shot = CMTimeGetSeconds(CMSampleBufferGetPresentationTimeStamp(sample));
    if (!(std::fabs(shot - start) < 0.5)) shot = start - 0.03;  // another clock: assume a usual delay
    VNDetectFaceLandmarksRequest* request = [[VNDetectFaceLandmarksRequest alloc] init];
    [_vision performRequests:@[ request ] onCVPixelBuffer:px error:nil];
    VNFaceObservation* face = nil;
    for (VNFaceObservation* f in request.results)
        if (!face || f.boundingBox.size.width > face.boundingBox.size.width) face = f;
    const CGSize size = CGSizeMake(CVPixelBufferGetWidth(px), CVPixelBufferGetHeight(px));
    double wide;
    {
        std::lock_guard<std::mutex> l(g.m);
        wide = g.wide;
    }
    const double focal = size.width / (2 * std::tan(0.5 * wide * M_PI / 180));
    std::array<Img, FaceModel::COUNT> img;
    Img eyes;
    PoseResult r;
    if (face.landmarks && face_points(face.landmarks, size, focal, img, eyes)) r = _solver.solve(_face.p, img);
    std::lock_guard<std::mutex> l(g.m);
    g.track_ms += 0.1 * (1e3 * (CACurrentMediaTime() - start) - g.track_ms);
    g.faces = static_cast<int>(request.results.count);
    if (!r.ok || r.error > 0.05) return;
    // The pose gives the distance; the pupils give the direction, more precisely.
    const double z = -r.pose.apply(_face.eyes)[2];
    if (z < 150 || z > 3000) return;
    g.raw = {eyes[0] * z, eyes[1] * z, z};
    if (shot - g.seen_time > 0.7) g.head.reset();
    g.head.update(g.raw, shot);
    g.seen = true, g.seen_time = shot;
}
@end

@interface RoomView : NSView
@property(strong) CATextLayer* hud;
@property(copy) void (^onKey)(unichar);
@end

@implementation RoomView
- (BOOL)acceptsFirstResponder {
    return YES;
}
- (BOOL)isFlipped {
    return NO;
}
- (void)keyDown:(NSEvent*)e {
    if (e.keyCode == 53) {
        self.onKey(27);
        return;
    }
    if (e.charactersIgnoringModifiers.length) self.onKey([e.charactersIgnoringModifiers.lowercaseString characterAtIndex:0]);
}
- (void)mouseMoved:(NSEvent*)e {
    const NSPoint p = [self convertPoint:e.locationInWindow fromView:nil];
    std::lock_guard<std::mutex> l(g.m);
    g.mouse.x = static_cast<float>((p.x / self.bounds.size.width - 0.5) * 2.2 * g.room.half_w);
    g.mouse.y = static_cast<float>((p.y / self.bounds.size.height - 0.5) * 2.2 * g.room.half_h);
}
- (void)mouseDragged:(NSEvent*)e {
    [self mouseMoved:e];
}
- (void)scrollWheel:(NSEvent*)e {
    std::lock_guard<std::mutex> l(g.m);
    g.mouse.z = std::min(1500.0f, std::max(200.0f, g.mouse.z - 2 * static_cast<float>(e.scrollingDeltaY)));
}
@end

@interface App : NSObject <NSApplicationDelegate, NSWindowDelegate>
@property int frames;            // > 0: draw this many images, print the times and quit
@property(copy) NSString* save;  // where to write the last image of that test
@end

@implementation App {
    NSWindow* _window;
    RoomView* _view;
    HeadCamera* _camera;
    CADisplayLink* _link;
    dispatch_semaphore_t _tick;
    std::thread _draw;
}

- (void)applicationDidFinishLaunching:(NSNotification*)n {
    (void)n;
    NSMenu* bar = [[NSMenu alloc] init];
    NSMenuItem* item = [bar addItemWithTitle:@"" action:nil keyEquivalent:@""];
    NSMenu* menu = [[NSMenu alloc] init];
    [menu addItemWithTitle:@"Full Screen" action:@selector(toggleFullScreen:) keyEquivalent:@"f"];
    [menu addItemWithTitle:@"Quit" action:@selector(terminate:) keyEquivalent:@"q"];
    item.submenu = menu;
    NSApp.mainMenu = bar;

    const NSRect screen = NSScreen.mainScreen.visibleFrame;
    const double w = std::min(1600.0, 0.8 * screen.size.width);
    _window = [[NSWindow alloc] initWithContentRect:NSMakeRect(0, 0, w, w * 9 / 16)
                                          styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                                                    NSWindowStyleMaskResizable | NSWindowStyleMaskMiniaturizable
                                            backing:NSBackingStoreBuffered
                                              defer:NO];
    _window.title = @"polypp window";
    _window.releasedWhenClosed = NO;
    _window.collectionBehavior = NSWindowCollectionBehaviorFullScreenPrimary;
    _window.acceptsMouseMovedEvents = YES;
    _window.delegate = self;
    _view = [[RoomView alloc] initWithFrame:_window.contentLayoutRect];
    _view.wantsLayer = YES;
    _view.layer.contentsGravity = kCAGravityResize;
    _view.layer.backgroundColor = NSColor.blackColor.CGColor;
    CATextLayer* hud = [CATextLayer layer];
    hud.fontSize = 13;
    hud.font = (__bridge CFTypeRef)[NSFont monospacedSystemFontOfSize:13 weight:NSFontWeightRegular];
    hud.foregroundColor = NSColor.whiteColor.CGColor;
    hud.backgroundColor = [NSColor.blackColor colorWithAlphaComponent:0.55].CGColor;
    hud.cornerRadius = 6;
    hud.contentsScale = NSScreen.mainScreen.backingScaleFactor;
    [_view.layer addSublayer:hud];
    _view.hud = hud;
    __weak App* me = self;
    _view.onKey = ^(unichar c) { [me key:c]; };
    _window.contentView = _view;
    [_window center];
    [_window makeFirstResponder:_view];
    [_window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    [self measure];

    NSUserDefaults* d = NSUserDefaults.standardUserDefaults;
    {
        std::lock_guard<std::mutex> l(g.m);
        g.mount.tilt = [d doubleForKey:@"tilt"], g.mount.turn = [d doubleForKey:@"turn"];
    }
    if (self.frames) {
        g_source = Source::AUTO;
    } else {
        _camera = [[HeadCamera alloc] init];
        [_camera start];
    }
    _tick = dispatch_semaphore_create(0);
    _link = [_view displayLinkWithTarget:self selector:@selector(tick:)];
    [_link addToRunLoop:NSRunLoop.mainRunLoop forMode:NSRunLoopCommonModes];
    _draw = std::thread([self] { [self drawLoop]; });
}

- (void)tick:(CADisplayLink*)link {
    (void)link;
    dispatch_semaphore_signal(_tick);
}

// Real size of the window and position of the camera, which sits above the screen.
- (void)measure {
    NSScreen* s = _window.screen ?: NSScreen.mainScreen;
    const CGDirectDisplayID id = [s.deviceDescription[@"NSScreenNumber"] unsignedIntValue];
    CGSize mm = CGDisplayScreenSize(id);
    if (mm.width < 50) mm = CGSizeMake(600, 600 * s.frame.size.height / s.frame.size.width);
    const double k = mm.width / s.frame.size.width;  // millimetres per point
    const NSRect r = [_window convertRectToScreen:[_view convertRect:_view.bounds toView:nil]];
    std::lock_guard<std::mutex> l(g.m);
    g.room.half_w = static_cast<float>(0.5 * k * r.size.width);
    g.room.half_h = static_cast<float>(0.5 * k * r.size.height);
    g.room.depth = 1.2f * g.room.half_w;
    g.mount.x = k * (NSMidX(s.frame) - NSMidX(r));
    g.mount.y = k * (NSMaxY(s.frame) - NSMidY(r)) + 15;
    g.max_width = static_cast<int>(std::min(2560.0, r.size.width * s.backingScaleFactor));
}
- (void)windowDidResize:(NSNotification*)n {
    (void)n;
    [self measure];
}
- (void)windowDidMove:(NSNotification*)n {
    (void)n;
    [self measure];
}
- (void)windowWillClose:(NSNotification*)n {
    (void)n;
    [NSApp terminate:nil];
}

- (void)key:(unichar)c {
    NSUserDefaults* d = NSUserDefaults.standardUserDefaults;
    if (c == 27) {
        if (_window.styleMask & NSWindowStyleMaskFullScreen) [_window toggleFullScreen:nil];
    } else if (c == 'f') {
        [_window toggleFullScreen:nil];
    } else if (c == 'q') {
        [NSApp terminate:nil];
    } else if (c == 'h') {
        g_hud = !g_hud;
    } else if (c == ' ') {
        g_pause = !g_pause;
    } else if (c == 'm') {
        g_source = g_source == Source::MOUSE ? Source::CAMERA : Source::MOUSE;
    } else if (c == 'a') {
        g_source = g_source == Source::AUTO ? Source::CAMERA : Source::AUTO;
    } else if (c == 'v') {
        [_camera nextCamera];
    } else if (c == 'c') {
        // The eyes are now straight in front of the centre of the window.
        std::lock_guard<std::mutex> l(g.m);
        if (!g.seen) return;
        g.mount.centre(g.raw);
        [d setDouble:g.mount.tilt forKey:@"tilt"];
        [d setDouble:g.mount.turn forKey:@"turn"];
    } else if (c == '+' || c == '=' || c == '-') {
        // The distance shown is too short (+) or too long (-): change the field of view.
        std::lock_guard<std::mutex> l(g.m);
        const double t = std::tan(0.5 * g.wide * M_PI / 180) * (c == '-' ? 1.03 : 1 / 1.03);
        g.wide = std::min(140.0, std::max(25.0, 2 * std::atan(t) * 180 / M_PI));
        [d setDouble:g.wide forKey:[@"wide " stringByAppendingString:@(g.camera.c_str())]];
    } else if (c == ',' || c == '.') {
        std::lock_guard<std::mutex> l(g.m);
        g.lead = std::min(0.12, std::max(0.0, g.lead + (c == '.' ? 0.005 : -0.005)));
    }
}

- (void)drawLoop {
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    Renderer renderer;
    Frame frame;
    double scene_time = 0, last = CACurrentMediaTime(), shown = last, fps = 60, ms = 12;
    int width = 1280, drawn = 0;
    V3 eye{0, 0, 600};
    std::vector<double> times;
    std::string hud;
    while (!g_quit) {
        dispatch_semaphore_wait(_tick, dispatch_time(DISPATCH_TIME_NOW, 100 * NSEC_PER_MSEC));
        while (dispatch_semaphore_wait(_tick, DISPATCH_TIME_NOW) == 0) {
        }
        @autoreleasepool {
            const double now = CACurrentMediaTime(), dt = std::min(0.1, now - last);
            last = now;
            if (!g_pause) scene_time += dt;
            Room room;
            int max_width;
            const Source source = g_source;
            {
                std::lock_guard<std::mutex> l(g.m);
                room = g.room, max_width = g.max_width;
                if (source == Source::CAMERA) {
                    if (g.head.started() && now - g.seen_time < 0.7) {
                        const D3 p = g.mount.to_window(g.head.at(now + g.lead));
                        const V3 to{static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(std::max(120.0, p[2]))};
                        // Joins smoothly after the face was lost, then follows it exactly.
                        const float far = std::sqrt(dot(to - eye, to - eye));
                        eye = far > 60 ? eye + (to - eye) * static_cast<float>(1 - std::exp(-12 * dt)) : to;
                    }
                } else if (source == Source::MOUSE) {
                    eye = g.mouse;
                } else {
                    const float t = static_cast<float>(0.7 * now);
                    eye = {0.9f * room.half_w * std::sin(t), 0.35f * room.half_h * std::sin(0.63f * t), 560 + 90 * std::sin(0.4f * t)};
                }
            }
            const int height = std::max(16, static_cast<int>(width * room.half_h / room.half_w));
            renderer.render(room, make_scene(room, static_cast<float>(scene_time)), eye, width, height, frame);
            if (self.frames) times.push_back(frame.total_ms);
            CFDataRef data = CFDataCreate(nullptr, reinterpret_cast<const UInt8*>(frame.bgra.data()), static_cast<CFIndex>(frame.bgra.size() * 4));
            CGDataProviderRef provider = CGDataProviderCreateWithCFData(data);
            CGColorSpaceRef space = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
            CGImageRef image = CGImageCreate(width, height, 8, 32, 4 * static_cast<size_t>(width), space,
                                             static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Little) | static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipFirst),
                                             provider, nullptr, true, kCGRenderingIntentDefault);
            CFRelease(data), CGDataProviderRelease(provider), CGColorSpaceRelease(space);
            fps += 0.05 * (1 / std::max(1e-3, now - shown) - fps);
            shown = now;
            if (drawn % 15 == 0) hud = [self hudText:frame fps:fps eye:eye source:source];
            NSString* text = g_hud ? @(hud.c_str()) : nil;
            RoomView* view = _view;
            id contents = (__bridge_transfer id)image;
            dispatch_async(dispatch_get_main_queue(), ^{
              [CATransaction begin];
              [CATransaction setDisableActions:YES];
              view.layer.contents = contents;
              view.hud.hidden = !text;
              if (text) {
                  view.hud.string = text;
                  view.hud.frame = CGRectMake(12, view.bounds.size.height - 12 - 118, 560, 118);
              }
              [CATransaction commit];
            });
            // The resolution follows the speed of the computer: 60 images per second come first.
            ms += 0.1 * (frame.total_ms - ms);
            if (++drawn % 20 == 0) {
                const double want = width * std::sqrt(13.0 / std::max(1.0, ms));
                if (std::fabs(want - width) > 0.05 * width || width > max_width)
                    width = std::max(640, std::min(max_width, static_cast<int>(want))) / 16 * 16;
            }
            if (self.frames && drawn == self.frames) {
                std::sort(times.begin(), times.end());
                std::printf("%d images, last one %d x %d; %.1f ms median, %.1f ms at 95%%, %.1f images per second\n%s\n", drawn, frame.width,
                            frame.height, times[times.size() / 2], times[times.size() * 95 / 100], fps, hud.c_str());
                if (self.save) {
                    NSBitmapImageRep* rep = [[NSBitmapImageRep alloc] initWithCGImage:(__bridge CGImageRef)contents];
                    [[rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}] writeToFile:self.save atomically:YES];
                }
                std::fflush(stdout);
                dispatch_async(dispatch_get_main_queue(), ^{ [NSApp terminate:nil]; });
                return;
            }
        }
    }
}

- (std::string)hudText:(const Frame&)f fps:(double)fps eye:(V3)eye source:(Source)source {
    char b[1024];
    std::lock_guard<std::mutex> l(g.m);
    const bool found = CACurrentMediaTime() - g.seen_time < 0.7;
    std::string from = source == Source::MOUSE  ? "mouse"
                       : source == Source::AUTO ? "automatic"
                                                : g.camera + (found ? "" : ": looking for a face");
    if (!g.note.empty()) from = g.note;
    std::snprintf(b, sizeof b,
                  " %.0f images/s at %d x %d, %.2f million polynomials per image\n"
                  " %.1f ms per image, %.0f%% of it in polypp\n"
                  " eyes %+.0f %+.0f mm, distance %.0f mm  (%s)\n"
                  " face found in %.0f ms, prediction %.0f ms, camera %.0f degrees\n"
                  " F full screen  C centre  +/- distance  ,/. prediction\n"
                  " V camera  M mouse  A automatic  space pause  H hide  Q quit",
                  fps, f.width, f.height, static_cast<double>(f.polynomials) / 1e6, f.total_ms, 100 * f.solver_share, eye.x, eye.y, eye.z,
                  from.c_str(), g.track_ms, 1e3 * g.lead, g.wide);
    return b;
}

- (NSApplicationTerminateReply)applicationShouldTerminate:(NSApplication*)a {
    (void)a;
    [_link invalidate];
    [_camera stop];
    g_quit = true;
    if (_draw.joinable()) _draw.join();
    return NSTerminateNow;
}
@end

int main(int argc, char** argv) {
    @autoreleasepool {
        App* app = [[App alloc] init];
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--test" && i + 1 < argc) app.frames = std::atoi(argv[++i]);
            if (a == "--save" && i + 1 < argc) app.save = @(argv[++i]);
        }
        [NSApplication sharedApplication];
        NSApp.activationPolicy = NSApplicationActivationPolicyRegular;
        NSApp.delegate = app;
        [NSApp run];
    }
    return 0;
}

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 polypp contributors
//
// Native zero-dependency macOS Cocoa (AppKit + CoreGraphics) 60 Hz interactive presenter
// for the polypp Real-Time Analytical Ray-Tracing Showcase.

#include "gui_cocoa.h"

#import <Cocoa/Cocoa.h>
#include <algorithm>
#include <cctype>
#include <cstring>

static void stop_cocoa_runloop(void) {
    [NSApp stop:nil];
    NSEvent* wakeup = [NSEvent otherEventWithType:NSEventTypeApplicationDefined
                                         location:NSZeroPoint
                                    modifierFlags:0
                                        timestamp:0
                                     windowNumber:0
                                          context:nil
                                          subtype:0
                                            data1:0
                                            data2:0];
    if (wakeup) {
        [NSApp postEvent:wakeup atStart:YES];
    }
}

@interface PolyppShowcaseView : NSView {
@public
    showcase::CocoaHostCallbacks* _cb;
    int _fbW;
    int _fbH;
    std::vector<std::uint32_t> _fb;
    CGColorSpaceRef _colorSpace;
}
- (void)presentNextFrame;
@end

@implementation PolyppShowcaseView

- (BOOL)isFlipped {
    return YES;
}

- (BOOL)acceptsFirstResponder {
    return YES;
}

- (void)mapPoint:(NSPoint)pt outX:(int*)ox outY:(int*)oy {
    const NSRect b = [self bounds];
    const double bw = std::max(1.0, static_cast<double>(b.size.width));
    const double bh = std::max(1.0, static_cast<double>(b.size.height));
    *ox = std::max(0, std::min(_fbW - 1, static_cast<int>(pt.x * static_cast<double>(_fbW) / bw)));
    *oy = std::max(0, std::min(_fbH - 1, static_cast<int>(pt.y * static_cast<double>(_fbH) / bh)));
}

- (void)presentNextFrame {
    if (!_cb || !_cb->on_frame) return;
    if (!_cb->on_frame(_fb)) {
        stop_cocoa_runloop();
        return;
    }
    [self setNeedsDisplay:YES];
}

- (void)drawRect:(NSRect)dirtyRect {
    (void)dirtyRect;
    if (_fb.size() < static_cast<std::size_t>(_fbW) * static_cast<std::size_t>(_fbH)) return;
    CGContextRef ctx = [[NSGraphicsContext currentContext] CGContext];
    if (!ctx) return;

    const std::size_t bytes = _fb.size() * sizeof(std::uint32_t);
    CGDataProviderRef provider = CGDataProviderCreateWithData(nullptr, _fb.data(), bytes, nullptr);
    if (!provider) return;

    // pack_bgra() stores 0xFFRRGGBB in little-endian memory ([B, G, R, A]) -> zero-copy CGImage!
    CGImageRef img = CGImageCreate(
        static_cast<size_t>(_fbW),
        static_cast<size_t>(_fbH),
        8, 32,
        static_cast<size_t>(_fbW) * 4,
        _colorSpace,
        static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Little | kCGImageAlphaNoneSkipFirst),
        provider, nullptr, false, kCGRenderingIntentDefault);
    if (img) {
        // Because isFlipped == YES, flip CTM back right-side-up for CGContextDrawImage.
        CGContextSaveGState(ctx);
        const NSRect b = [self bounds];
        CGContextTranslateCTM(ctx, 0.0, b.size.height);
        CGContextScaleCTM(ctx, 1.0, -1.0);
        CGContextDrawImage(ctx, CGRectMake(0.0, 0.0, b.size.width, b.size.height), img);
        CGContextRestoreGState(ctx);
        CGImageRelease(img);
    }
    CGDataProviderRelease(provider);
}

- (void)mouseDown:(NSEvent*)event {
    if (!_cb || !_cb->on_mouse_down) return;
    int mx = 0, my = 0;
    [self mapPoint:[self convertPoint:[event locationInWindow] fromView:nil] outX:&mx outY:&my];
    _cb->on_mouse_down(0, mx, my);
}

- (void)mouseDragged:(NSEvent*)event {
    if (!_cb || !_cb->on_mouse_drag) return;
    int mx = 0, my = 0;
    [self mapPoint:[self convertPoint:[event locationInWindow] fromView:nil] outX:&mx outY:&my];
    _cb->on_mouse_drag(0, mx, my);
}

- (void)mouseUp:(NSEvent*)event {
    (void)event;
    if (_cb && _cb->on_mouse_up) _cb->on_mouse_up(0);
}

- (void)rightMouseDown:(NSEvent*)event {
    if (!_cb || !_cb->on_mouse_down) return;
    int mx = 0, my = 0;
    [self mapPoint:[self convertPoint:[event locationInWindow] fromView:nil] outX:&mx outY:&my];
    _cb->on_mouse_down(1, mx, my);
}

- (void)rightMouseDragged:(NSEvent*)event {
    if (!_cb || !_cb->on_mouse_drag) return;
    int mx = 0, my = 0;
    [self mapPoint:[self convertPoint:[event locationInWindow] fromView:nil] outX:&mx outY:&my];
    _cb->on_mouse_drag(1, mx, my);
}

- (void)rightMouseUp:(NSEvent*)event {
    (void)event;
    if (_cb && _cb->on_mouse_up) _cb->on_mouse_up(1);
}

- (void)mouseMoved:(NSEvent*)event {
    if (!_cb || !_cb->on_mouse_move) return;
    int mx = 0, my = 0;
    [self mapPoint:[self convertPoint:[event locationInWindow] fromView:nil] outX:&mx outY:&my];
    _cb->on_mouse_move(mx, my);
}

- (void)keyDown:(NSEvent*)event {
    if (!_cb || !_cb->on_key_down) return;
    const unsigned short kc = [event keyCode];
    if (kc == 53) { _cb->on_key_down(0, showcase::CocoaSpecialKey::ESCAPE); return; }
    if (kc == 48) { _cb->on_key_down(0, showcase::CocoaSpecialKey::TAB); return; }
    if (kc == 49) { _cb->on_key_down(0, showcase::CocoaSpecialKey::SPACE); return; }
    if (kc == 126) { _cb->on_key_down(0, showcase::CocoaSpecialKey::UP); return; }
    if (kc == 125) { _cb->on_key_down(0, showcase::CocoaSpecialKey::DOWN); return; }

    NSString* chars = [event charactersIgnoringModifiers];
    if ([chars length] > 0) {
        const unichar u = [chars characterAtIndex:0];
        if (u < 128) {
            _cb->on_key_down(static_cast<char>(std::toupper(static_cast<unsigned char>(u))),
                             showcase::CocoaSpecialKey::NONE);
        }
    }
}

- (void)dealloc {
    if (_colorSpace) CGColorSpaceRelease(_colorSpace);
    [super dealloc];
}

@end

@interface PolyppWindowDelegate : NSObject <NSWindowDelegate>
- (void)quitMenuAction:(id)sender;
@end

@implementation PolyppWindowDelegate
- (void)windowWillClose:(NSNotification*)notification {
    (void)notification;
    stop_cocoa_runloop();
}
- (void)quitMenuAction:(id)sender {
    (void)sender;
    stop_cocoa_runloop();
}
@end

namespace showcase {

int run_cocoa_window(int width, int height, const std::string& title, CocoaHostCallbacks cb) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyRegular];

        PolyppWindowDelegate* delegate = [[PolyppWindowDelegate alloc] init];

        // Minimal macOS application menu so Cmd+Q / Cmd+W behave natively in .app bundles.
        NSMenu* mainMenu = [[NSMenu alloc] init];
        NSMenuItem* appMenuItem = [[NSMenuItem alloc] init];
        [mainMenu addItem:appMenuItem];
        NSMenu* appMenu = [[NSMenu alloc] initWithTitle:@"polypp Raytrace Showcase"];
        NSMenuItem* quitItem = [[NSMenuItem alloc] initWithTitle:@"Quit polypp Raytrace Showcase"
                                                          action:@selector(quitMenuAction:)
                                                   keyEquivalent:@"q"];
        [quitItem setTarget:delegate];
        [appMenu addItem:quitItem];
        [appMenuItem setSubmenu:appMenu];
        [NSApp setMainMenu:mainMenu];

        const NSRect frame = NSMakeRect(60.0, 60.0, static_cast<CGFloat>(width), static_cast<CGFloat>(height));
        const NSWindowStyleMask style =
            NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
            NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable;
        NSWindow* win = [[NSWindow alloc] initWithContentRect:frame
                                                    styleMask:style
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        [win setTitle:[NSString stringWithUTF8String:title.c_str()]];
        [win setAcceptsMouseMovedEvents:YES];
        [win setDelegate:delegate];

        PolyppShowcaseView* view = [[PolyppShowcaseView alloc] initWithFrame:frame];
        [view setAutoresizingMask:(NSViewWidthSizable | NSViewHeightSizable)];
        view->_cb = &cb;
        view->_fbW = width;
        view->_fbH = height;
        view->_colorSpace = CGColorSpaceCreateDeviceRGB();
        [win setContentView:view];
        [win center];
        [win makeFirstResponder:view];
        [win makeKeyAndOrderFront:nil];
        [NSApp activateIgnoringOtherApps:YES];

        NSTimer* timer = [NSTimer scheduledTimerWithTimeInterval:(1.0 / 60.0)
                                                          target:view
                                                        selector:@selector(presentNextFrame)
                                                        userInfo:nil
                                                         repeats:YES];
        [[NSRunLoop mainRunLoop] addTimer:timer forMode:NSRunLoopCommonModes];

        [NSApp run];

        [timer invalidate];
        [win close];
        [quitItem release];
        [appMenu release];
        [appMenuItem release];
        [mainMenu release];
        [view release];
        [delegate release];
        [win release];
    }
    return 0;
}

} // namespace showcase

#import <Cocoa/Cocoa.h>
#import <InputMethodKit/InputMethodKit.h>
#import <Carbon/Carbon.h>
#include "tiger_ffi.h"

static TigerEngineHandle *gEngine = NULL;

static NSString *resolveDataDir(void) {
    const char *envDir = getenv("TIGER_DATA_DIR");
    if (envDir != NULL && envDir[0] != '\0') {
        NSString *p = [NSString stringWithUTF8String:envDir];
        if ([[NSFileManager defaultManager] fileExistsAtPath:p]) {
            return p;
        }
    }
    NSString *resPath = [[NSBundle mainBundle] resourcePath];
    if (resPath != nil) {
        NSString *bundleData = [resPath stringByAppendingPathComponent:@"data"];
        if ([[NSFileManager defaultManager] fileExistsAtPath:bundleData]) {
            return bundleData;
        }
    }
    return @"data";
}

static NSString *resolveUserDir(void) {
    NSFileManager *fm = [NSFileManager defaultManager];
    const char *envDir = getenv("TIGER_USER_DATA_DIR");
    NSString *dir = nil;
    if (envDir != NULL && envDir[0] != '\0') {
        dir = [NSString stringWithUTF8String:envDir];
    } else {
        NSArray<NSURL *> *urls = [fm URLsForDirectory:NSApplicationSupportDirectory
                                            inDomains:NSUserDomainMask];
        if (urls.count > 0) {
            dir = [[urls[0] URLByAppendingPathComponent:@"tiger-mixed-ime" isDirectory:YES] path];
        } else {
            dir = [NSHomeDirectory() stringByAppendingPathComponent:@"Library/Application Support/tiger-mixed-ime"];
        }
    }
    if (dir != nil) {
        [fm createDirectoryAtPath:dir
      withIntermediateDirectories:YES
                       attributes:nil
                            error:nil];
    }
    return dir;
}

static TigerEngineHandle *sharedEngine(void) {
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        NSString *dir = resolveDataDir();
        NSString *userDir = resolveUserDir();
        gEngine = tiger_engine_new_with_user_dir([dir UTF8String], userDir ? [userDir UTF8String] : NULL);
        if (gEngine == NULL) {
            NSLog(@"[tiger-mixed-ime] Failed to load engine from %@ (userDir=%@)", dir, userDir);
        } else {
            NSLog(@"[tiger-mixed-ime] Loaded engine from %@ (userDir=%@)", dir, userDir);
        }
    });
    return gEngine;
}

static NSString *jsonEscape(NSString *str) {
    if (str == nil) return @"";
    NSData *data = [NSJSONSerialization dataWithJSONObject:@[str] options:0 error:nil];
    if (data == nil) return @"";
    NSString *arr = [[NSString alloc] initWithData:data encoding:NSUTF8StringEncoding];
    if (arr.length < 4) return @"";
    // Strip leading `["` and trailing `"]`
    return [arr substringWithRange:NSMakeRange(2, arr.length - 4)];
}

@interface TigerCandidatePanel : NSPanel
@property (nonatomic, strong) NSTextField *preeditLabel;
@property (nonatomic, strong) NSTextField *candidatesLabel;
+ (instancetype)sharedPanel;
- (void)updateWithSnapshot:(NSDictionary *)snapshot nearRect:(NSRect)cursorRect;
- (void)hidePanel;
@end

@implementation TigerCandidatePanel

+ (instancetype)sharedPanel {
    static TigerCandidatePanel *panel = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        NSRect frame = NSMakeRect(0, 0, 360, 76);
        panel = [[TigerCandidatePanel alloc]
            initWithContentRect:frame
                      styleMask:(NSWindowStyleMaskBorderless | NSWindowStyleMaskNonactivatingPanel)
                        backing:NSBackingStoreBuffered
                          defer:NO];
        panel.level = NSPopUpMenuWindowLevel;
        panel.floatingPanel = YES;
        panel.hidesOnDeactivate = NO;
        panel.opaque = NO;
        panel.backgroundColor = [NSColor clearColor];
        panel.hasShadow = YES;
        panel.collectionBehavior =
            NSWindowCollectionBehaviorCanJoinAllSpaces | NSWindowCollectionBehaviorFullScreenAuxiliary;

        NSVisualEffectView *bg = [[NSVisualEffectView alloc] initWithFrame:frame];
        bg.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        bg.material = NSVisualEffectMaterialPopover;
        bg.blendingMode = NSVisualEffectBlendingModeBehindWindow;
        bg.state = NSVisualEffectStateActive;
        bg.wantsLayer = YES;
        bg.layer.cornerRadius = 10.0;
        bg.layer.masksToBounds = YES;
        bg.layer.borderWidth = 0.5;
        bg.layer.borderColor = [[NSColor separatorColor] CGColor];

        NSTextField *preedit = [NSTextField labelWithString:@""];
        preedit.translatesAutoresizingMaskIntoConstraints = NO;
        preedit.lineBreakMode = NSLineBreakByTruncatingHead;
        preedit.font = [NSFont systemFontOfSize:14.0 weight:NSFontWeightMedium];

        NSTextField *cands = [NSTextField labelWithString:@""];
        cands.translatesAutoresizingMaskIntoConstraints = NO;
        cands.lineBreakMode = NSLineBreakByTruncatingTail;
        cands.font = [NSFont systemFontOfSize:15.0 weight:NSFontWeightRegular];

        [bg addSubview:preedit];
        [bg addSubview:cands];

        [NSLayoutConstraint activateConstraints:@[
            [preedit.topAnchor constraintEqualToAnchor:bg.topAnchor constant:8.0],
            [preedit.leadingAnchor constraintEqualToAnchor:bg.leadingAnchor constant:12.0],
            [preedit.trailingAnchor constraintLessThanOrEqualToAnchor:bg.trailingAnchor constant:-12.0],

            [cands.topAnchor constraintEqualToAnchor:preedit.bottomAnchor constant:6.0],
            [cands.leadingAnchor constraintEqualToAnchor:bg.leadingAnchor constant:12.0],
            [cands.trailingAnchor constraintLessThanOrEqualToAnchor:bg.trailingAnchor constant:-12.0],
            [cands.bottomAnchor constraintEqualToAnchor:bg.bottomAnchor constant:-8.0],
        ]];

        panel.contentView = bg;
        panel.preeditLabel = preedit;
        panel.candidatesLabel = cands;
    });
    return panel;
}

- (void)hidePanel {
    [self orderOut:nil];
}

- (void)updateWithSnapshot:(NSDictionary *)snapshot nearRect:(NSRect)cursorRect {
    NSArray *segments = snapshot[@"preedit_segments"];
    NSArray *candidates = snapshot[@"candidates"];
    NSString *rawDisplay = snapshot[@"raw_display"];

    if ((segments == nil || segments.count == 0) &&
        (candidates == nil || candidates.count == 0) &&
        (rawDisplay == nil || rawDisplay.length == 0)) {
        [self hidePanel];
        return;
    }

    NSMutableAttributedString *preeditAttr = [[NSMutableAttributedString alloc] init];
    if (segments != nil && segments.count > 0) {
        for (NSDictionary *seg in segments) {
            NSString *disp = seg[@"display"] ?: @"";
            BOOL frozen = [seg[@"frozen"] boolValue];
            NSString *style = seg[@"style"] ?: @"";
            NSString *badge = ([seg[@"badge"] isKindOfClass:[NSString class]]) ? seg[@"badge"] : nil;

            NSColor *color = [NSColor labelColor];
            if (frozen) {
                color = [NSColor secondaryLabelColor];
            } else if ([style isEqualToString:@"en_auto"] || [style isEqualToString:@"en_cap"] ||
                       [style isEqualToString:@"en_verbatim"]) {
                color = [NSColor systemBlueColor];
            } else if ([style isEqualToString:@"py_lookup"]) {
                color = [NSColor systemPurpleColor];
            }

            NSMutableDictionary *attrs = [@{
                NSFontAttributeName: [NSFont systemFontOfSize:14.0 weight:frozen ? NSFontWeightRegular : NSFontWeightMedium],
                NSForegroundColorAttributeName: color,
            } mutableCopy];
            if (!frozen) {
                attrs[NSUnderlineStyleAttributeName] = @(NSUnderlineStyleSingle);
            }
            [preeditAttr appendAttributedString:[[NSAttributedString alloc] initWithString:disp attributes:attrs]];

            if (badge != nil && badge.length > 0) {
                NSDictionary *badgeAttrs = @{
                    NSFontAttributeName: [NSFont systemFontOfSize:10.0 weight:NSFontWeightSemibold],
                    NSForegroundColorAttributeName: [NSColor systemOrangeColor],
                };
                NSString *bStr = [NSString stringWithFormat:@"[%@]", badge];
                [preeditAttr appendAttributedString:[[NSAttributedString alloc] initWithString:bStr attributes:badgeAttrs]];
            }
        }
    } else if (rawDisplay.length > 0) {
        [preeditAttr appendAttributedString:[[NSAttributedString alloc]
            initWithString:rawDisplay
                attributes:@{
                    NSFontAttributeName: [NSFont systemFontOfSize:14.0],
                    NSForegroundColorAttributeName: [NSColor labelColor],
                }]];
    }

    NSMutableAttributedString *candsAttr = [[NSMutableAttributedString alloc] init];
    NSUInteger count = MIN(candidates.count, 8);
    for (NSUInteger i = 0; i < count; i++) {
        NSDictionary *c = candidates[i];
        NSString *text = c[@"text"] ?: @"";
        NSString *comment = ([c[@"comment"] isKindOfClass:[NSString class]]) ? c[@"comment"] : nil;
        if (i > 0) {
            [candsAttr appendAttributedString:[[NSAttributedString alloc] initWithString:@"   "]];
        }
        NSColor *numColor = (i == 0) ? [NSColor controlAccentColor] : [NSColor tertiaryLabelColor];
        NSColor *txtColor = (i == 0) ? [NSColor controlAccentColor] : [NSColor labelColor];
        NSFont *txtFont = [NSFont systemFontOfSize:15.0 weight:(i == 0 ? NSFontWeightSemibold : NSFontWeightRegular)];

        NSString *num = [NSString stringWithFormat:@"%lu.", (unsigned long)(i + 1)];
        [candsAttr appendAttributedString:[[NSAttributedString alloc] initWithString:num attributes:@{
            NSFontAttributeName: [NSFont monospacedDigitSystemFontOfSize:13.0 weight:NSFontWeightMedium],
            NSForegroundColorAttributeName: numColor,
        }]];
        [candsAttr appendAttributedString:[[NSAttributedString alloc] initWithString:text attributes:@{
            NSFontAttributeName: txtFont,
            NSForegroundColorAttributeName: txtColor,
        }]];
        if (comment != nil && comment.length > 0 && i < 3) {
            NSString *cmt = [NSString stringWithFormat:@" %@", comment];
            [candsAttr appendAttributedString:[[NSAttributedString alloc] initWithString:cmt attributes:@{
                NSFontAttributeName: [NSFont systemFontOfSize:11.0],
                NSForegroundColorAttributeName: [NSColor secondaryLabelColor],
            }]];
        }
    }

    NSInteger pageIndex = [snapshot[@"page_index"] integerValue];
    NSInteger totalPages = [snapshot[@"total_pages"] integerValue];
    if (totalPages > 1) {
        NSString *pageStr = [NSString stringWithFormat:@"   %ld/%ld", (long)(pageIndex + 1), (long)totalPages];
        [candsAttr appendAttributedString:[[NSAttributedString alloc] initWithString:pageStr attributes:@{
            NSFontAttributeName: [NSFont monospacedDigitSystemFontOfSize:11.0 weight:NSFontWeightMedium],
            NSForegroundColorAttributeName: [NSColor tertiaryLabelColor],
        }]];
    }

    self.preeditLabel.attributedStringValue = preeditAttr;
    self.candidatesLabel.attributedStringValue = candsAttr;

    NSSize pSize = [preeditAttr size];
    NSSize cSize = [candsAttr size];
    CGFloat width = MIN(MAX(MAX(pSize.width, cSize.width) + 28.0, 180.0), 760.0);
    CGFloat height = ceil(pSize.height + cSize.height + 24.0);

    NSRect screenFrame = [[NSScreen mainScreen] visibleFrame];
    for (NSScreen *s in [NSScreen screens]) {
        if (NSPointInRect(cursorRect.origin, s.frame)) {
            screenFrame = s.visibleFrame;
            break;
        }
    }

    CGFloat x = cursorRect.origin.x;
    CGFloat y = cursorRect.origin.y - height - 6.0;
    if (x + width > NSMaxX(screenFrame)) {
        x = NSMaxX(screenFrame) - width - 8.0;
    }
    if (x < NSMinX(screenFrame)) {
        x = NSMinX(screenFrame) + 8.0;
    }
    if (y < NSMinY(screenFrame)) {
        y = cursorRect.origin.y + MAX(cursorRect.size.height, 20.0) + 6.0;
    }

    [self setFrame:NSMakeRect(x, y, width, height) display:YES];
    [self orderFrontRegardless];
}

@end

@interface TigerInputController : IMKInputController
@property (nonatomic, assign) uint64_t sessionId;
@property (nonatomic, assign) BOOL isComposing;
@property (nonatomic, copy) NSString *currentMode;
@end

@implementation TigerInputController

- (instancetype)initWithServer:(IMKServer *)server delegate:(id)delegate client:(id)inputClient {
    self = [super initWithServer:server delegate:delegate client:inputClient];
    if (self != nil) {
        TigerEngineHandle *eng = sharedEngine();
        if (eng != NULL) {
            self.sessionId = tiger_session_create(eng);
        }
        self.isComposing = NO;
        self.currentMode = @"idle";
    }
    return self;
}

- (void)dealloc {
    if (self.sessionId != 0 && gEngine != NULL) {
        tiger_session_destroy(gEngine, self.sessionId);
        self.sessionId = 0;
    }
}

- (void)activateServer:(id)sender {
    [super activateServer:sender];
    [[TigerCandidatePanel sharedPanel] hidePanel];
}

- (void)deactivateServer:(id)sender {
    [self commitComposition:sender];
    [[TigerCandidatePanel sharedPanel] hidePanel];
    [super deactivateServer:sender];
}

- (void)commitComposition:(id)sender {
    if (!self.isComposing || self.sessionId == 0 || gEngine == NULL) {
        return;
    }
    char *raw = tiger_process_key_json(gEngine, self.sessionId, "{\"type\":\"space\"}", false);
    if (raw != NULL) {
        NSData *data = [NSData dataWithBytes:raw length:strlen(raw)];
        tiger_string_free(raw);
        NSDictionary *snap = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        NSString *committed = ([snap[@"committed"] isKindOfClass:[NSString class]]) ? snap[@"committed"] : nil;
        if (committed.length > 0 && [sender respondsToSelector:@selector(insertText:replacementRange:)]) {
            [sender insertText:committed replacementRange:NSMakeRange(NSNotFound, NSNotFound)];
        }
    }
    self.isComposing = NO;
    self.currentMode = @"idle";
    [[TigerCandidatePanel sharedPanel] hidePanel];
}

- (NSString *)actionJsonForEvent:(NSEvent *)event {
    NSEventModifierFlags mods = event.modifierFlags & NSEventModifierFlagDeviceIndependentFlagsMask;
    if (mods & (NSEventModifierFlagCommand | NSEventModifierFlagControl | NSEventModifierFlagOption)) {
        return nil;
    }

    unsigned short keyCode = event.keyCode;
    switch (keyCode) {
        case 49: // Space
            return self.isComposing ? @"{\"type\":\"space\"}" : nil;
        case 36: // Return
        case 76: // Keypad Enter
            return self.isComposing ? @"{\"type\":\"enter\"}" : nil;
        case 51: // Backspace
            return self.isComposing ? @"{\"type\":\"backspace\"}" : nil;
        case 53: // Escape
            return self.isComposing ? @"{\"type\":\"escape\"}" : nil;
        case 121: // PageDown
            return self.isComposing ? @"{\"type\":\"page_next\"}" : nil;
        case 116: // PageUp
            return self.isComposing ? @"{\"type\":\"page_prev\"}" : nil;
        default:
            break;
    }

    NSString *chars = event.characters;
    if (chars == nil || chars.length != 1) {
        return nil;
    }
    unichar ch = [chars characterAtIndex:0];

    BOOL inVerbatimOrCap = [self.currentMode isEqualToString:@"verbatim_span"] ||
                           [self.currentMode isEqualToString:@"cap_span"];
    if (self.isComposing && !inVerbatimOrCap && !(mods & NSEventModifierFlagShift)) {
        if (ch == '=') {
            return @"{\"type\":\"page_next\"}";
        }
        if (ch == '-') {
            return @"{\"type\":\"page_prev\"}";
        }
    }

    // While composing, route digits '1'..'9' as `KeyAction::Char` so `Session`
    // uniformly handles `VerbatimSpan`, `CapSpan`, `Ident`, `EngAuto`, and
    // `SelectCandidate` (supporting `python3`/`http2`/`sha256` and `page_size = 9`).
    BOOL isLower = (ch >= 'a' && ch <= 'z');
    BOOL isUpper = (ch >= 'A' && ch <= 'Z');
    BOOL isSpecial = (ch == '\'' || ch == ';' || ch == '`' || ch == '/' ||
                      ch == ',' || ch == '.' || ch == '?' || ch == '!' ||
                      ch == '"' || ch == '-' || ch == '_' || ch == ':' ||
                      (self.isComposing && ch >= '0' && ch <= '9') ||
                      (self.isComposing && inVerbatimOrCap && ch >= 0x21 && ch <= 0x7E));

    if (!isLower && !isUpper && !isSpecial) {
        return nil;
    }

    if (!self.isComposing && !isLower && !isUpper &&
        ch != '\'' && ch != ';' && ch != '`' && ch != '/' &&
        ch != ',' && ch != '.' && ch != '?' && ch != '!' && ch != '"') {
        return nil;
    }

    NSString *esc = jsonEscape(chars);
    return [NSString stringWithFormat:@"{\"type\":\"char\",\"ch\":\"%@\"}", esc];
}

- (BOOL)handleEvent:(NSEvent *)event client:(id)sender {
    if (event.type != NSEventTypeKeyDown) {
        return NO;
    }
    if (IsSecureEventInputEnabled()) {
        return NO;
    }
    TigerEngineHandle *eng = sharedEngine();
    if (eng == NULL || self.sessionId == 0) {
        return NO;
    }

    NSString *actionJson = [self actionJsonForEvent:event];
    if (actionJson == nil) {
        return NO;
    }

    char *resp = tiger_process_key_json(eng, self.sessionId, [actionJson UTF8String], false);
    if (resp == NULL) {
        return NO;
    }
    NSData *data = [NSData dataWithBytes:resp length:strlen(resp)];
    tiger_string_free(resp);

    NSDictionary *snap = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
    if (![snap isKindOfClass:[NSDictionary class]]) {
        return NO;
    }

    NSString *committed = ([snap[@"committed"] isKindOfClass:[NSString class]]) ? snap[@"committed"] : nil;
    if (committed.length > 0) {
        [sender insertText:committed replacementRange:NSMakeRange(NSNotFound, NSNotFound)];
    }

    NSArray *segments = snap[@"preedit_segments"];
    NSString *rawDisplay = snap[@"raw_display"] ?: @"";
    NSString *mode = ([snap[@"mode"] isKindOfClass:[NSString class]]) ? snap[@"mode"] : @"idle";
    if (segments.count > 0 || rawDisplay.length > 0) {
        self.isComposing = YES;
        self.currentMode = mode;
        NSMutableAttributedString *marked = [[NSMutableAttributedString alloc] init];
        if (segments.count > 0) {
            for (NSDictionary *seg in segments) {
                NSString *disp = seg[@"display"] ?: @"";
                BOOL frozen = [seg[@"frozen"] boolValue];
                NSDictionary *attrs = @{
                    NSUnderlineStyleAttributeName: @(frozen ? NSUnderlineStyleNone : NSUnderlineStyleSingle),
                };
                [marked appendAttributedString:[[NSAttributedString alloc] initWithString:disp attributes:attrs]];
            }
        } else {
            [marked appendAttributedString:[[NSAttributedString alloc]
                initWithString:rawDisplay
                    attributes:@{NSUnderlineStyleAttributeName: @(NSUnderlineStyleSingle)}]];
        }
        [sender setMarkedText:marked
               selectionRange:NSMakeRange(marked.length, 0)
             replacementRange:NSMakeRange(NSNotFound, NSNotFound)];

        NSRect cursorRect = NSZeroRect;
        if ([sender respondsToSelector:@selector(attributesForCharacterIndex:lineHeightRectangle:)]) {
            [sender attributesForCharacterIndex:0 lineHeightRectangle:&cursorRect];
        }
        [[TigerCandidatePanel sharedPanel] updateWithSnapshot:snap nearRect:cursorRect];
    } else {
        if (self.isComposing) {
            [sender setMarkedText:@""
                   selectionRange:NSMakeRange(0, 0)
                 replacementRange:NSMakeRange(NSNotFound, NSNotFound)];
        }
        self.isComposing = NO;
        self.currentMode = @"idle";
        [[TigerCandidatePanel sharedPanel] hidePanel];
    }

    return YES;
}

@end

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        NSString *bundleId = [[NSBundle mainBundle] bundleIdentifier] ?: @"io.github.tiger-mixed-ime.inputmethod";
        NSString *connName = [[NSBundle mainBundle] objectForInfoDictionaryKey:@"InputMethodConnectionName"]
                             ?: @"tiger-mixed-ime_Connection";
        (void)sharedEngine();
        IMKServer *server = [[IMKServer alloc] initWithName:connName bundleIdentifier:bundleId];
        if (server == nil) {
            NSLog(@"[tiger-mixed-ime] Failed to create IMKServer (%@ / %@)", connName, bundleId);
            return 1;
        }
        [[NSApplication sharedApplication] run];
    }
    return 0;
}

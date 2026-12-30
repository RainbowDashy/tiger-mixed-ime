// ResponseRouter / DigitTracker / Utf 单测。

#include "Protocol.h"
#include "ResponseRouter.h"
#include "TestHarness.h"
#include "Utf.h"

#include <string>
#include <vector>

using namespace windlinux;

namespace {

struct FakeSink : TextSink {
    std::vector<std::string> ops;
    std::string preedit;
    size_t caret = 0;
    std::string committed;

    void commitText(const std::string& t) override
    {
        ops.push_back("commit:" + t);
        committed += t;
    }
    void setPreedit(const std::string& t, size_t c) override
    {
        ops.push_back("preedit:" + t);
        preedit = t;
        caret = c;
    }
};

Bytes le32(uint32_t v)
{
    return {uint8_t(v), uint8_t(v >> 8), uint8_t(v >> 16), uint8_t(v >> 24)};
}

void put(Bytes& b, uint32_t v)
{
    Bytes x = le32(v);
    b.insert(b.end(), x.begin(), x.end());
}

void put(Bytes& b, const std::string& s)
{
    b.insert(b.end(), s.begin(), s.end());
}

Frame mk(uint16_t cmd, Bytes p = {})
{
    Frame f;
    f.cmd = cmd;
    f.payload = std::move(p);
    return f;
}

Frame commit(const std::string& text, uint32_t flags = 0, const std::string& comp = "")
{
    Bytes p;
    put(p, flags);
    put(p, uint32_t(text.size()));
    put(p, uint32_t(comp.size()));
    put(p, text);
    put(p, comp);
    return mk(CMD_COMMIT_TEXT, p);
}

Frame update(const std::string& text, uint32_t caret)
{
    Bytes p;
    put(p, caret);
    put(p, text);
    return mk(CMD_UPDATE_COMPOSITION, p);
}

void TestBasicFlow()
{
    CASE("组字 → 上屏：预编辑随 UpdateComposition 走，CommitText 先上屏再清预编辑");
    ResponseRouter r;
    FakeSink s;
    CHECK(r.apply(update("ni", 2), &s));
    CHECK(s.preedit == "ni");
    CHECK_EQ(s.caret, size_t(2));
    CHECK(r.hasComposition());
    CHECK(r.apply(commit("你好"), &s));
    CHECK(s.committed == "你好");
    CHECK(s.preedit.empty());
    CHECK(!r.hasComposition());
    // 顺序：先上屏再清（Fcitx5 的 commitString 不会顺带清 client preedit；反过来 Electron 冷启动会丢字）
    CHECK(s.ops.size() == 3 && s.ops[1] == "commit:你好" && s.ops[2] == "preedit:");

    CASE("CommitText 带 newComposition：先上屏、清旧预编辑、再开新预编辑");
    FakeSink s2;
    CHECK(r.apply(update("gg", 2), &s2));
    CHECK(r.apply(commit("工", COMMIT_FLAG_HAS_NEW_COMPOSITION, "a"), &s2));
    CHECK(s2.committed == "工");
    CHECK(s2.preedit == "a");
    CHECK(s2.ops.size() == 4 && s2.ops[1] == "commit:工" && s2.ops[2] == "preedit:"
          && s2.ops[3] == "preedit:a");
}

void TestCaretIsUtf16ToBytes()
{
    CASE("组合内光标：服务端 UTF-16 码元 → Fcitx5 UTF-8 字节");
    ResponseRouter r;
    FakeSink s;
    r.apply(update("你好a", 2), &s); // 光标在「好」之后
    CHECK_EQ(s.caret, size_t(6));
    r.apply(update("𠀀x", 2), &s); // 扩展 B 区：1 个字 = 2 个 UTF-16 码元 = 4 字节
    CHECK_EQ(s.caret, size_t(4));
    r.apply(update("ab", 99), &s); // 越界钳到串尾
    CHECK_EQ(s.caret, size_t(2));
}

void TestPassThroughAndClear()
{
    CASE("PassThrough → false；ClearComposition 遇宿主快捷键 → false");
    ResponseRouter r;
    FakeSink s;
    CHECK(!r.apply(mk(CMD_PASS_THROUGH), &s));
    r.apply(update("n", 1), &s);
    CHECK(r.apply(mk(CMD_CLEAR_COMPOSITION), &s));
    CHECK(s.preedit.empty());
    r.apply(update("n", 1), &s);
    CHECK(!r.apply(mk(CMD_CLEAR_COMPOSITION), &s, /*hostShortcut=*/true)); // Ctrl+C 不被吞
    CHECK(r.apply(mk(CMD_CONSUMED), &s));
    CHECK(r.apply(mk(CMD_STATUS_UPDATE), &s)); // 未专门处理的 cmd：默认消费
}

void TestDigitTracker()
{
    CASE("数字后智能标点记账：上屏数字记、汉字清零；透传键按产出记；快捷键不记");
    ResponseRouter r;
    FakeSink s;
    r.apply(commit("12"), &s);
    CHECK_EQ(r.digitTracker().prevChar(), uint16_t('2'));
    r.apply(commit("你"), &s);
    CHECK_EQ(r.digitTracker().prevChar(), uint16_t(0));
    r.noteKeyPassthrough(0x33, 0);
    CHECK_EQ(r.digitTracker().prevChar(), uint16_t('3'));
    r.noteKeyPassthrough(0x33, KEYMOD_SHIFT); // '#'
    CHECK_EQ(r.digitTracker().prevChar(), uint16_t(0));
    r.noteKeyPassthrough(0x65, 0); // VK_NUMPAD5
    CHECK_EQ(r.digitTracker().prevChar(), uint16_t('5'));
    r.noteKeyPassthrough(0x32, KEYMOD_CTRL);
    CHECK_EQ(r.digitTracker().prevChar(), uint16_t(0));
    r.apply(commit("7"), nullptr); // 没写进文档就不记账
    CHECK_EQ(r.digitTracker().prevChar(), uint16_t(0));

    CASE("数字后只认记账：宿主光标前的旧数字不算，非数字照报");
    DigitTracker t;
    CHECK_EQ(t.resolve(uint16_t('3')), uint16_t(0));          // 光标停在旧数字后
    CHECK_EQ(t.resolve(uint16_t(0x3002)), uint16_t(0x3002)); // 「。」照报
    CHECK_EQ(t.resolve(0), uint16_t(0));
    t.noteKeyPassthrough(0x35, 0);
    CHECK_EQ(t.resolve(0), uint16_t('5'));                   // 读不到宿主
    CHECK_EQ(t.resolve(uint16_t('5')), uint16_t('5'));       // 宿主读到的正是它
    CHECK_EQ(t.resolve(uint16_t(0x5BF9)), uint16_t('5'));    // surrounding 异步滞后的旧字「对」
}

void TestUtf()
{
    CASE("Utf：UTF-16 长度 / 偏移换算 / 末位码点");
    CHECK_EQ(utf16Length("a你𠀀"), size_t(4));
    CHECK_EQ(utf16OffsetToUtf8("a你𠀀", 2), size_t(4));
    CHECK_EQ(utf16OffsetToUtf8("a你𠀀", 3), size_t(8)); // 代理对中间 → 向后取整
    CHECK_EQ(utf16OffsetToUtf8("a你𠀀", 4), size_t(8));
    CHECK_EQ(lastCodepoint("x9"), uint32_t('9'));
    CHECK_EQ(lastCodepoint(""), 0u);
    CHECK_EQ(utf16Length(std::string("\xff", 1)), size_t(1)); // 非法字节不崩
}

} // namespace

int main()
{
    TestBasicFlow();
    TestCaretIsUtf16ToBytes();
    TestPassThroughAndClear();
    TestDigitTracker();
    TestUtf();
    TEST_MAIN_END();
}

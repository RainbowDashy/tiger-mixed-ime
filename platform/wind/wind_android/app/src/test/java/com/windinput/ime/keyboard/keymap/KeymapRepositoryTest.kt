package com.windinput.ime.keyboard.keymap

import com.windinput.ime.keyboard.KeyboardLayer
import com.windinput.ime.keyboard.KeyboardLayouts
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertSame
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class KeymapRepositoryTest {
    @get:Rule
    val tmp = TemporaryFolder()

    @Test
    fun noFilesReturnsSameInstance() {
        val repo = KeymapRepository(File(tmp.root, "none.toml"), {})
        assertSame(KeyboardLayouts.qwerty, repo.apply(KeyboardLayouts.qwerty, KeyboardLayer.LETTERS))
        assertTrue(repo.prefersNumberPad9(defaultPad9 = true))
        assertFalse(repo.prefersNumberPad9(defaultPad9 = false))
        assertEquals("", repo.touchSelectBindings(KeyboardLayouts.qwerty))
    }

    @Test
    fun handWrittenFileOverlaysEditorFilePerGesture() {
        val editor = File(tmp.root, "keymap_editor.toml").apply {
            writeText(
                """
                version = 1
                [layer.letters.key.z]
                swipe_up = "（"
                swipe_down = { func = "copy" }
                [layer.letters.key.comma]
                tap = { func = "candidate_2" }
                """.trimIndent(),
            )
        }
        val user = File(tmp.root, "keymap.toml").apply {
            writeText(
                """
                version = 1
                [layer.letters.key.z]
                swipe_up = "{"
                [layer.letters.key.comma]
                tap = "、"
                """.trimIndent(),
            )
        }
        val repo = KeymapRepository(user, {}, editor)
        val merged = repo.apply(KeyboardLayouts.qwerty, KeyboardLayer.LETTERS).flatten()
        val z = merged.first { it.id == "z" }
        assertEquals('{', z.swipeUp)
        assertEquals(KeyOutput.Func("copy"), z.downOut)
        assertEquals(KeyOutput.Text("、"), merged.first { it.id == "comma" }.tapOut)
        assertEquals("", repo.touchSelectBindings(KeyboardLayouts.qwerty))
    }

    @Test
    fun tooNewUserFileStillReportsTooNew() {
        val user = File(tmp.root, "keymap.toml").apply { writeText("version = 99\n") }
        val repo = KeymapRepository(user, {})
        assertTrue(repo.tooNew)
    }
}

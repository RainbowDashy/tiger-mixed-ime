package com.windinput.ime.service

import com.windinput.ime.service.EditorSceneStateMachine.LangTransition
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class EditorScenePolicyTest {

    private val flagNoSuggestions = 0x00080000

    @Test
    fun detectsTextAndNumericPasswords() {
        assertTrue(isPasswordInputType(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_PASSWORD))
        assertTrue(isPasswordInputType(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD))
        assertTrue(isPasswordInputType(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_WEB_PASSWORD))
        assertTrue(isPasswordInputType(EditorScenePolicy.TYPE_CLASS_NUMBER or EditorScenePolicy.TYPE_NUMBER_VARIATION_PASSWORD))

        assertFalse(isPasswordInputType(EditorScenePolicy.TYPE_CLASS_TEXT))
        assertFalse(isPasswordInputType(EditorScenePolicy.TYPE_CLASS_NUMBER))
        assertFalse(isPasswordInputType(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_URI))
        assertFalse(isPasswordInputType(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_EMAIL_ADDRESS))
    }

    @Test
    fun detectsUriAndEmailOnlyOnNonPasswordTextFields() {
        assertEquals(
            EditorFieldScene.URI,
            detectFieldScene(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_URI),
        )
        assertEquals(
            EditorFieldScene.URI,
            detectFieldScene(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_URI or flagNoSuggestions),
        )
        assertEquals(
            EditorFieldScene.EMAIL,
            detectFieldScene(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_EMAIL_ADDRESS),
        )
        assertEquals(
            EditorFieldScene.EMAIL,
            detectFieldScene(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS),
        )

        // 普通文本、密码框、数字密码与非文本类型一律返回 NORMAL
        assertEquals(EditorFieldScene.NORMAL, detectFieldScene(EditorScenePolicy.TYPE_CLASS_TEXT))
        assertEquals(
            EditorFieldScene.NORMAL,
            detectFieldScene(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_PASSWORD),
        )
        assertEquals(
            EditorFieldScene.NORMAL,
            detectFieldScene(EditorScenePolicy.TYPE_CLASS_TEXT or EditorScenePolicy.TYPE_TEXT_VARIATION_WEB_PASSWORD),
        )
        assertEquals(
            EditorFieldScene.NORMAL,
            detectFieldScene(EditorScenePolicy.TYPE_CLASS_NUMBER or EditorScenePolicy.TYPE_NUMBER_VARIATION_PASSWORD),
        )
        assertEquals(
            EditorFieldScene.NORMAL,
            detectFieldScene(EditorScenePolicy.TYPE_CLASS_NUMBER or EditorScenePolicy.TYPE_TEXT_VARIATION_URI),
        )
        assertEquals(EditorFieldScene.NORMAL, detectFieldScene(0))
    }

    @Test
    fun stateMachineAutoSwitchesToEnglishAndRestoresChinese() {
        val sm = EditorSceneStateMachine()
        assertFalse(sm.isAutoSwitchedEnglish)

        assertEquals(LangTransition.SWITCH_TO_ENGLISH, sm.onFieldStart(EditorFieldScene.URI, isCurrentlyEnglish = false))
        assertTrue(sm.isAutoSwitchedEnglish)

        // 从 URI 直接切到 EMAIL（已处于英文）保持标记，离开回 NORMAL 再恢复中文
        assertEquals(LangTransition.NONE, sm.onFieldStart(EditorFieldScene.EMAIL, isCurrentlyEnglish = true))
        assertTrue(sm.isAutoSwitchedEnglish)

        assertEquals(LangTransition.RESTORE_CHINESE, sm.onFieldStart(EditorFieldScene.NORMAL, isCurrentlyEnglish = true))
        assertFalse(sm.isAutoSwitchedEnglish)

        // 再次进入 NORMAL 不重复恢复
        assertEquals(LangTransition.NONE, sm.onFieldStart(EditorFieldScene.NORMAL, isCurrentlyEnglish = false))
    }

    @Test
    fun stateMachineRespectsInitialEnglishAndManualSwitchBack() {
        val sm = EditorSceneStateMachine()

        // 进入 URI 时本身就是英文，不记自动切换，离开时不强行改回中文
        assertEquals(LangTransition.NONE, sm.onFieldStart(EditorFieldScene.URI, isCurrentlyEnglish = true))
        assertFalse(sm.isAutoSwitchedEnglish)
        assertEquals(LangTransition.NONE, sm.onFieldStart(EditorFieldScene.NORMAL, isCurrentlyEnglish = true))

        // 进入 EMAIL 时从中文自动切英文，用户随后手动切回中文 → 清零标记，离开不再触发恢复
        assertEquals(LangTransition.SWITCH_TO_ENGLISH, sm.onFieldStart(EditorFieldScene.EMAIL, isCurrentlyEnglish = false))
        assertTrue(sm.isAutoSwitchedEnglish)
        sm.onManualLangSwitch()
        assertFalse(sm.isAutoSwitchedEnglish)
        assertEquals(LangTransition.NONE, sm.onFieldStart(EditorFieldScene.NORMAL, isCurrentlyEnglish = false))
    }

    @Test
    fun manualSwitchBlocksAutoSwitchOnlyWithinSameEditorSession() {
        val sm = EditorSceneStateMachine()

        // 新输入框 session=1：自动切英文
        assertEquals(
            LangTransition.SWITCH_TO_ENGLISH,
            sm.onFieldStart(EditorFieldScene.URI, isCurrentlyEnglish = false, editorSession = 1L),
        )
        assertTrue(sm.isAutoSwitchedEnglish)

        // 用户手动切回中文：同框 restartInput 或收起再弹出（session 仍为 1）不再强行切回英文
        sm.onManualLangSwitch(editorSession = 1L)
        assertFalse(sm.isAutoSwitchedEnglish)
        assertEquals(
            LangTransition.NONE,
            sm.onFieldStart(EditorFieldScene.URI, isCurrentlyEnglish = false, editorSession = 1L),
        )
        assertFalse(sm.isAutoSwitchedEnglish)

        // 切到新的输入框 session=2：恢复自动检测并重新切英文
        assertEquals(
            LangTransition.SWITCH_TO_ENGLISH,
            sm.onFieldStart(EditorFieldScene.EMAIL, isCurrentlyEnglish = false, editorSession = 2L),
        )
        assertTrue(sm.isAutoSwitchedEnglish)

        // 切回普通输入框 session=3：正常恢复中文
        assertEquals(
            LangTransition.RESTORE_CHINESE,
            sm.onFieldStart(EditorFieldScene.NORMAL, isCurrentlyEnglish = true, editorSession = 3L),
        )
        assertFalse(sm.isAutoSwitchedEnglish)
    }

    @Test
    fun skippingFieldStartForPasswordPreservesAutoSwitchedFlagUntilNormal() {
        val sm = EditorSceneStateMachine()
        assertEquals(
            LangTransition.SWITCH_TO_ENGLISH,
            sm.onFieldStart(EditorFieldScene.EMAIL, isCurrentlyEnglish = false, editorSession = 10L),
        )
        assertTrue(sm.isAutoSwitchedEnglish)

        // 密码框 session=11 不调用 onFieldStart，标记保持，直到后续进入普通框 session=12 才恢复中文
        assertEquals(
            LangTransition.RESTORE_CHINESE,
            sm.onFieldStart(EditorFieldScene.NORMAL, isCurrentlyEnglish = true, editorSession = 12L),
        )
        assertFalse(sm.isAutoSwitchedEnglish)
    }
}

package com.windinput.ime.service

/** 输入框场景（纯 JVM 判定，供布局覆写与中英自动切换共用） */
enum class EditorFieldScene { NORMAL, URI, EMAIL }

/**
 * 网址 / 邮箱场景识别常量（Android `InputType` 标准十六进制掩码），
 * 零 `android.*` 依赖，便于纯 JVM 单测。
 */
object EditorScenePolicy {
    const val TYPE_MASK_CLASS = 0x0000000f
    const val TYPE_MASK_VARIATION = 0x00000ff0

    const val TYPE_CLASS_TEXT = 0x00000001
    const val TYPE_CLASS_NUMBER = 0x00000002

    const val TYPE_TEXT_VARIATION_URI = 0x00000010
    const val TYPE_TEXT_VARIATION_EMAIL_ADDRESS = 0x00000020
    const val TYPE_TEXT_VARIATION_PASSWORD = 0x00000080
    const val TYPE_TEXT_VARIATION_VISIBLE_PASSWORD = 0x00000090
    const val TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS = 0x000000d0
    const val TYPE_TEXT_VARIATION_WEB_PASSWORD = 0x000000e0

    const val TYPE_NUMBER_VARIATION_PASSWORD = 0x00000010
}

/** 是否为密码输入框（同时覆盖文本密码与 `TYPE_CLASS_NUMBER` 数字密码） */
fun isPasswordInputType(inputType: Int): Boolean {
    val inputClass = inputType and EditorScenePolicy.TYPE_MASK_CLASS
    val variation = inputType and EditorScenePolicy.TYPE_MASK_VARIATION
    return when (inputClass) {
        EditorScenePolicy.TYPE_CLASS_TEXT -> variation == EditorScenePolicy.TYPE_TEXT_VARIATION_PASSWORD ||
            variation == EditorScenePolicy.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD ||
            variation == EditorScenePolicy.TYPE_TEXT_VARIATION_WEB_PASSWORD
        EditorScenePolicy.TYPE_CLASS_NUMBER -> variation == EditorScenePolicy.TYPE_NUMBER_VARIATION_PASSWORD
        else -> false
    }
}

/** 仅在 `TYPE_CLASS_TEXT` 且非密码框时识别 `URI` / `EMAIL`，其余均归为 `NORMAL` */
fun detectFieldScene(inputType: Int): EditorFieldScene {
    if ((inputType and EditorScenePolicy.TYPE_MASK_CLASS) != EditorScenePolicy.TYPE_CLASS_TEXT) {
        return EditorFieldScene.NORMAL
    }
    if (isPasswordInputType(inputType)) return EditorFieldScene.NORMAL
    return when (inputType and EditorScenePolicy.TYPE_MASK_VARIATION) {
        EditorScenePolicy.TYPE_TEXT_VARIATION_URI -> EditorFieldScene.URI
        EditorScenePolicy.TYPE_TEXT_VARIATION_EMAIL_ADDRESS,
        EditorScenePolicy.TYPE_TEXT_VARIATION_WEB_EMAIL_ADDRESS,
        -> EditorFieldScene.EMAIL
        else -> EditorFieldScene.NORMAL
    }
}

/**
 * 网址 / 邮箱场景下的自动中英切换状态机：
 * - 进 `URI` / `EMAIL` 且当前为中文 → 自动切英文并记住 `autoSwitchedEnglish = true`；
 * - 进 `NORMAL` 且 `autoSwitchedEnglish == true` → 恢复中文并清零标记；
 * - 用户在场景内手动切换中英 → 清零标记并记住当前 `editorSession`，
 *   同一输入框内即使遭遇 `restartInput` 或同框收起再弹出也不再强行切回英文；
 *   切到新的 `editorSession`（新输入框）后恢复自动检测。
 */
class EditorSceneStateMachine {
    enum class LangTransition { NONE, SWITCH_TO_ENGLISH, RESTORE_CHINESE }

    private var autoSwitchedEnglish: Boolean = false
    private var currentSession: Long = 0L
    private var manualOverrideSession: Long? = null

    val isAutoSwitchedEnglish: Boolean
        get() = autoSwitchedEnglish

    fun onFieldStart(
        scene: EditorFieldScene,
        isCurrentlyEnglish: Boolean,
        editorSession: Long = 0L,
    ): LangTransition {
        if (editorSession != currentSession) {
            currentSession = editorSession
            manualOverrideSession = null
        }
        return when (scene) {
            EditorFieldScene.URI, EditorFieldScene.EMAIL -> {
                if (manualOverrideSession == editorSession) {
                    LangTransition.NONE
                } else if (!isCurrentlyEnglish) {
                    autoSwitchedEnglish = true
                    LangTransition.SWITCH_TO_ENGLISH
                } else {
                    LangTransition.NONE
                }
            }
            EditorFieldScene.NORMAL -> {
                if (autoSwitchedEnglish) {
                    autoSwitchedEnglish = false
                    LangTransition.RESTORE_CHINESE
                } else {
                    LangTransition.NONE
                }
            }
        }
    }

    fun onManualLangSwitch(editorSession: Long = currentSession) {
        autoSwitchedEnglish = false
        manualOverrideSession = editorSession
    }
}

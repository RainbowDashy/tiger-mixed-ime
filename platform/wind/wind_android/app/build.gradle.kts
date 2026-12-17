// Modified 2026-12-14 for tiger-mixed-ime (rebranded to dev.tigerime.wind.android,
// removed network/anyFile sync, added 16 KB page alignment & mmap-ready asset rules).

import java.util.Properties
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    alias(libs.plugins.android.application)
    alias(libs.plugins.kotlin.android)
    alias(libs.plugins.kotlin.compose)
}

android {
    namespace = "com.windinput.ime"
    compileSdk = 37
    compileSdkMinor = 0

    defaultConfig {
        applicationId = "dev.tigerime.wind.android"
        minSdk = 26
        targetSdk = 36
        versionCode = System.getenv("TIGER_APP_VERSION_CODE")?.toIntOrNull()?.coerceAtLeast(1) ?: 1
        versionName = System.getenv("TIGER_APP_VERSION")?.takeIf(String::isNotBlank) ?: "0.1.0-tiger"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
        ndk {
            val requestedAbis = (System.getenv("TIGER_ANDROID_ABIS") ?: "arm64-v8a")
                .split(",")
                .map(String::trim)
                .filter(String::isNotEmpty)
            abiFilters.addAll(requestedAbis)
        }
    }

    val localProps = Properties().apply {
        val f = rootProject.file("local.properties")
        if (f.isFile) f.inputStream().use { load(it) }
    }
    val envSigning = listOf(
        "TIGER_ANDROID_KEYSTORE",
        "TIGER_ANDROID_KEYSTORE_PASSWORD",
        "TIGER_ANDROID_KEY_ALIAS",
        "TIGER_ANDROID_KEY_PASSWORD",
    ).map { System.getenv(it)?.takeIf(String::isNotBlank) }.takeIf { values -> values.all { it != null } }
    val propSigning = listOf(
        "signing.storeFile", "signing.storePassword", "signing.keyAlias", "signing.keyPassword",
    ).map { localProps.getProperty(it)?.takeIf(String::isNotBlank) }.takeIf { values -> values.all { it != null } }
    val releaseSigning = envSigning ?: propSigning

    signingConfigs {
        getByName("debug") {
            val bundledDebug = rootProject.file("keystore/debug.keystore")
            if (bundledDebug.isFile) {
                storeFile = bundledDebug
                storePassword = "android"
                keyAlias = "androiddebugkey"
                keyPassword = "android"
            }
        }
        if (releaseSigning != null) {
            create("release") {
                val (store, storePass, alias, keyPass) = releaseSigning
                val storeCandidate = File(store!!)
                storeFile = if (storeCandidate.isAbsolute) storeCandidate else rootProject.file(store)
                storePassword = storePass
                keyAlias = alias
                keyPassword = keyPass
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
            signingConfig = signingConfigs.getByName("debug")
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            signingConfig = if (releaseSigning != null) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
        }
    }

    // Android 15+ 16 KB page-size compatibility (uncompressed 16 KB-aligned JNI libs)
    // and stripped debug/build metadata. Engine assets are extracted by AssetsInstaller
    // on first launch via assets.open(), so letting AAPT2 Deflate-compress them inside
    // the APK shrinks downloads by ~18-25 MB without affecting runtime mmap or alignment.
    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
        resources {
            excludes += setOf(
                "DebugProbesKt.bin",
                "kotlin-tooling-metadata.json",
                "META-INF/*.version",
            )
        }
    }

    androidResources {
        localeFilters += listOf("zh", "zh-rCN", "zh-rHK", "zh-rTW", "en")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = false
    }

    lint {
        checkReleaseBuilds = System.getenv("TIGER_SKIP_RELEASE_LINT") != "1"
    }

    applicationVariants.all {
        val variant = this
        if (variant.buildType.name == "release") {
            outputs.all {
                (this as com.android.build.gradle.internal.api.BaseVariantOutputImpl).outputFileName =
                    "TigerWindAndroid-${variant.versionName}.apk"
            }
        }
    }
}

kotlin {
    compilerOptions {
        jvmTarget.set(JvmTarget.JVM_17)
    }
}

tasks.withType<Test>().configureEach {
    inputs.dir("src/main/assets").withPathSensitivity(PathSensitivity.RELATIVE)
}

dependencies {
    implementation(libs.androidx.core.ktx)
    implementation(libs.androidx.activity.compose)
    implementation(libs.androidx.customview)
    implementation(platform(libs.androidx.compose.bom))
    implementation(libs.androidx.compose.ui)
    implementation(libs.androidx.compose.foundation)
    implementation(libs.androidx.compose.ui.tooling.preview)
    debugImplementation(libs.androidx.compose.ui.tooling)
    implementation(libs.miuix.ui)
    implementation(libs.miuix.icons)
    implementation(libs.miuix.preference)
    implementation(libs.tomlj)
    implementation(libs.androidx.recyclerview)
    implementation(libs.jna) { artifact { type = "aar" } }
    implementation(libs.kotlinx.coroutines)

    testImplementation(libs.junit)
    testImplementation(libs.org.json)
    androidTestImplementation(libs.androidx.test.runner)
    androidTestImplementation(libs.androidx.test.ext.junit)
}

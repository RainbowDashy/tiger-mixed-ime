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
        versionCode = 1
        versionName = "0.1.0-tiger"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    val localProps = Properties().apply {
        val f = rootProject.file("local.properties")
        if (f.isFile) f.inputStream().use { load(it) }
    }
    val personalSigning = listOf(
        "signing.storeFile", "signing.storePassword", "signing.keyAlias", "signing.keyPassword",
    ).map { localProps.getProperty(it) }.takeIf { values -> values.all { it != null } }

    signingConfigs {
        if (personalSigning != null) {
            create("release") {
                val (store, storePass, alias, keyPass) = personalSigning
                storeFile = rootProject.file(store!!)
                storePassword = storePass
                keyAlias = alias
                keyPassword = keyPass
            }
        }
    }

    buildTypes {
        debug {
            isMinifyEnabled = false
        }
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro",
            )
            if (personalSigning != null) {
                signingConfig = signingConfigs.getByName("release")
            }
        }
    }

    // Android 15+ 16 KB page-size compatibility & zero-copy mmap-ready asset staging.
    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }

    androidResources {
        noCompress += listOf("tigerdict", "bin", "tgrnn", "tsv")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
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

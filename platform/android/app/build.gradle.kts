plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.serialization")
}

android {
    namespace = "com.tigerime.android"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    val appVersion = System.getenv("APP_VERSION")?.trim()?.takeIf { it.isNotEmpty() } ?: "0.1.0"
    val keystorePath = System.getenv("ANDROID_KEYSTORE_PATH")?.trim()?.takeIf { it.isNotEmpty() }
    val keystorePassword = System.getenv("ANDROID_KEYSTORE_PASSWORD")?.takeIf { it.isNotEmpty() }
    val keyAliasEnv = System.getenv("ANDROID_KEY_ALIAS")?.trim()?.takeIf { it.isNotEmpty() }
    val keyPasswordEnv = System.getenv("ANDROID_KEY_PASSWORD")?.takeIf { it.isNotEmpty() }
    val hasReleaseKeystore = keystorePath != null &&
        file(keystorePath).isFile &&
        keystorePassword != null &&
        keyAliasEnv != null &&
        keyPasswordEnv != null

    defaultConfig {
        applicationId = "com.tigerime.android"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = appVersion

        ndk {
            val abis = (System.getenv("TIGER_ANDROID_ABIS") ?: "arm64-v8a")
                .split(",").map { it.trim() }.filter { it.isNotEmpty() }
            abiFilters.addAll(abis)
        }
    }

    signingConfigs {
        if (hasReleaseKeystore) {
            create("release") {
                storeFile = file(keystorePath!!)
                storePassword = keystorePassword
                keyAlias = keyAliasEnv
                keyPassword = keyPasswordEnv
            }
        }
    }

    androidResources {
        noCompress += listOf("bin", "tgrnn", "tigerdict")
    }

    packaging {
        jniLibs {
            // Required for Android 15+ 16 KB page-size alignment.
            useLegacyPackaging = false
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = if (hasReleaseKeystore) {
                signingConfigs.getByName("release")
            } else {
                signingConfigs.getByName("debug")
            }
        }
        debug {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }
}

val prepareTigerAssets by tasks.registering(Exec::class) {
    workingDir = rootProject.projectDir
    commandLine("bash", "scripts/prepare_assets.sh")
}

tasks.named("preBuild") {
    dependsOn(prepareTigerAssets)
}

dependencies {
    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.appcompat:appcompat:1.7.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
    implementation("androidx.webkit:webkit:1.12.1")
}

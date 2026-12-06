plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.serialization")
}

android {
    namespace = "com.tigerime.android"
    compileSdk = 35
    ndkVersion = "27.2.12479018"

    defaultConfig {
        applicationId = "com.tigerime.android"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"

        ndk {
            val abis = (System.getenv("TIGER_ANDROID_ABIS") ?: "arm64-v8a")
                .split(",")
                .map { it.trim() }
                .filter { it.isNotEmpty() }
            abiFilters.addAll(abis)
        }
    }

    androidResources {
        // Keep binary dictionaries and mmap models uncompressed so APK install doesn't waste CPU
        // inflating quantized weights and first-boot extraction runs at raw flash copy speed.
        noCompress += listOf("bin", "tgrnn", "tigerdict")
    }

    packaging {
        jniLibs {
            // Required for Android 15+ 16 KB page-size alignment inside the APK.
            useLegacyPackaging = false
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
            // Sign release builds with debug key when no release keystore is supplied so sideloading works out of the box.
            signingConfig = signingConfigs.getByName("debug")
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
    implementation("com.google.android.material:material:1.12.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.9.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.7.3")
    implementation("androidx.webkit:webkit:1.12.1")
}

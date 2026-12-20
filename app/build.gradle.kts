plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "cz.chramosil.titulky_mobil"
    compileSdk = 35

    defaultConfig {
        applicationId = "cz.chramosil.titulky_mobil"
        minSdk = 26
        targetSdk = 35
        versionCode = 1
        versionName = "0.1.0"
        ndk {
            // Vosk AAR nese nativní knihovny pro tyto ABI
            abiFilters += listOf("arm64-v8a", "armeabi-v7a", "x86_64")
        }
    }

    buildTypes {
        release {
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
    androidResources {
        // modely v assets jsou binární, GCC je nemá kompilovat
        noCompress += listOf("onnx", "bin", "zip")
    }
}

dependencies {
    implementation("com.alphacephei:vosk-android:0.3.75")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.32.0")
    // ML Kit GenAI Speech Recognition (Basic, on-device) — alternativní ASR motor
    // pro jazyky s podporovaným locale (EN/DE/FR/IT/ES/PL/RUS). CZ/UK zůstávají Vosk.
    implementation("com.google.mlkit:genai-speech-recognition:1.0.0-beta1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("androidx.appcompat:appcompat:1.7.0")
}
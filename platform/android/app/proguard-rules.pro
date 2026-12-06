# Keep JNI bridge & WebView JavascriptInterface entry points intact under R8 minification
-keep class com.tigerime.android.bridge.** { *; }
-keepclassmembers class * {
    @android.webkit.JavascriptInterface <methods>;
}

# Keep kotlinx.serialization generated serializers
-keepattributes *Annotation*, InnerClasses
-dontnote kotlinx.serialization.AnnotationsKt
-keepclassmembers class kotlinx.serialization.json.** {
    *** Companion;
}
-keepclasseswithmembers class kotlinx.serialization.json.** {
    kotlinx.serialization.KSerializer serializer(...);
}
-keep,includedescriptorclasses class com.tigerime.android.**$$serializer { *; }
-keepclassmembers class com.tigerime.android.** {
    *** Companion;
}
-keepclasseswithmembers class com.tigerime.android.** {
    kotlinx.serialization.KSerializer serializer(...);
}

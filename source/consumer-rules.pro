-keep class com.dingxie.latens.NativePipeline {
    native <methods>;
}
-keepclassmembers class com.dingxie.latens.Camera2RawInput {
    android.media.Image imageOwner;
    java.nio.ByteBuffer plane;
    int rowStride;
    int pixelStride;
    float[] blackLevels;
    int whiteLevel;
    float[] shadingGains;
    int shadingColumns;
    int shadingRows;
    long exposureTimeNs;
    int iso;
}

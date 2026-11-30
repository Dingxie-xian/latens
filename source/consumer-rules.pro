-keep class app.flash.rawpipeline.NativePipeline {
    native <methods>;
}
-keepclassmembers class app.flash.rawpipeline.Camera2RawInput {
    android.media.Image imageOwner;
    java.nio.ByteBuffer plane;
    int rowStride;
    int pixelStride;
    float[] blackLevels;
    int whiteLevel;
    float[] shadingGains;
    int shadingColumns;
    int shadingRows;
    double exposureSeconds;
    long exposureTimeNs;
    int iso;
    float aperture;
    double[] noiseProfile;
    float[] highlightColorGains;
}

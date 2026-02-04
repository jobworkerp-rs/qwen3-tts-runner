extern crate prost_build;

fn main() {
    prost_build::Config::new()
        .protoc_arg("--experimental_allow_proto3_optional")
        .type_attribute(
            ".",
            "#[derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)]",
        )
        .compile_protos(
            &[
                "protobuf/qwen3_tts_settings.proto",
                "protobuf/preset_voice_args.proto",
                "protobuf/voice_clone_args.proto",
                "protobuf/voice_design_args.proto",
                "protobuf/tts_result.proto",
            ],
            &["protobuf"],
        )
        .unwrap();
}

# The YOLOv8s model compiled for the Hailo-8L.
{ fetchurl, lib }:
fetchurl {
  pname = "hailo-yolov8s";
  version = "2.18.0";
  url = "https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.18.0/hailo8l/yolov8s.hef";
  hash = "sha256-FycKNbzz4nqNzR366NMooxMYu3xbfHpyU5K4PQCGQsY=";
  meta = {
    description = "YOLOv8s object detection model compiled for the Hailo-8L";
    homepage = "https://github.com/hailo-ai/hailo_model_zoo";
    license = lib.licenses.agpl3Only;
  };
}

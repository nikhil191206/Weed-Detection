import 'package:camera/camera.dart';
import 'package:flutter/material.dart';
import 'package:image_picker/image_picker.dart';
import 'package:permission_handler/permission_handler.dart';
import '../theme/app_theme.dart';
import '../widgets/tap_scale.dart';
import 'results_screen.dart';

class ScanScreen extends StatefulWidget {
  const ScanScreen({super.key});

  @override
  State<ScanScreen> createState() => _ScanScreenState();
}

class _ScanScreenState extends State<ScanScreen> {
  // Only the first back lens and first front lens — devices with extra
  // (ultra-wide/telephoto) back lenses would otherwise need several taps
  // before the flip button ever reached the front camera.
  List<CameraDescription> _usableCameras = [];
  int _cameraIndex = 0;
  CameraController? _controller;
  String? _error;
  bool _switching = false;

  @override
  void initState() {
    super.initState();
    _initCamera();
  }

  Future<void> _initCamera() async {
    try {
      final status = await Permission.camera.request();
      if (!status.isGranted) {
        setState(() => _error = 'Camera permission was denied. Enable it in system settings to scan.');
        return;
      }
      final cameras = await availableCameras();
      if (cameras.isEmpty) {
        setState(() => _error = 'No camera found on this device.');
        return;
      }
      CameraDescription? back;
      CameraDescription? front;
      for (final c in cameras) {
        if (c.lensDirection == CameraLensDirection.back) back ??= c;
        if (c.lensDirection == CameraLensDirection.front) front ??= c;
      }
      _usableCameras = [?back, ?front];
      if (_usableCameras.isEmpty) _usableCameras = [cameras.first];
      await _startController(0);
    } catch (e) {
      if (!mounted) return;
      setState(() => _error = 'Camera unavailable: $e');
    }
  }

  Future<void> _startController(int index) async {
    final controller =
        CameraController(_usableCameras[index], ResolutionPreset.high, enableAudio: false);
    await controller.initialize();
    if (!mounted) {
      controller.dispose();
      return;
    }
    setState(() {
      _controller = controller;
      _cameraIndex = index;
    });
  }

  Future<void> _switchCamera() async {
    if (_usableCameras.length < 2 || _switching) return;
    setState(() => _switching = true);
    final old = _controller;
    final nextIndex = (_cameraIndex + 1) % _usableCameras.length;
    try {
      await _startController(nextIndex);
    } finally {
      await old?.dispose();
      if (mounted) setState(() => _switching = false);
    }
  }

  Future<void> _pickFromGallery() async {
    try {
      final picked = await ImagePicker().pickImage(source: ImageSource.gallery);
      if (picked == null || !mounted) return;
      Navigator.of(context).pushReplacement(
        MaterialPageRoute(builder: (_) => ResultsScreen(imagePath: picked.path)),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Could not open gallery: $e')));
    }
  }

  Future<void> _capture() async {
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) return;
    try {
      final file = await controller.takePicture();
      if (!mounted) return;
      Navigator.of(context).pushReplacement(
        MaterialPageRoute(builder: (_) => ResultsScreen(imagePath: file.path)),
      );
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(SnackBar(content: Text('Capture failed: $e')));
    }
  }

  @override
  void dispose() {
    _controller?.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final topSafeInset = MediaQuery.of(context).viewPadding.top.clamp(16.0, 60.0);
    return Scaffold(
      backgroundColor: AppColors.canvas,
      body: Column(
        children: [
          SizedBox(height: topSafeInset),
          _buildHeader(context),
          SizedBox(
            height: MediaQuery.of(context).size.height * 0.55,
            width: double.infinity,
            child: _buildCameraView(),
          ),
          Expanded(
            child: Center(
              child: Row(
                mainAxisAlignment: MainAxisAlignment.center,
                children: [
                  _trayIcon(Icons.image_rounded, _pickFromGallery),
                  const SizedBox(width: 34),
                  _captureButton(),
                  const SizedBox(width: 34),
                  _trayIcon(Icons.cameraswitch_rounded, _switchCamera),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildHeader(BuildContext context) {
    return Padding(
      padding: const EdgeInsets.fromLTRB(18, 8, 18, 10),
      child: Row(
        mainAxisAlignment: MainAxisAlignment.spaceBetween,
        children: [
          Row(
            children: [
              Container(
                width: 8,
                height: 8,
                decoration: const BoxDecoration(color: AppColors.primary, shape: BoxShape.circle),
              ),
              const SizedBox(width: 8),
              Text('Scanning', style: AppTextStyles.h3),
            ],
          ),
          TapScale(
            onTap: () => Navigator.of(context).pop(),
            child: Container(
              width: 34,
              height: 34,
              decoration: BoxDecoration(
                color: AppColors.secondary,
                borderRadius: BorderRadius.circular(10),
              ),
              child: const Icon(Icons.close_rounded, color: Colors.white, size: 18),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildCameraView() {
    if (_error != null) {
      return Container(
        color: AppColors.secondary,
        alignment: Alignment.center,
        padding: const EdgeInsets.all(24),
        child: Text(_error!, style: const TextStyle(color: Colors.white), textAlign: TextAlign.center),
      );
    }
    final controller = _controller;
    if (controller == null || !controller.value.isInitialized) {
      return Container(
        color: AppColors.secondary,
        alignment: Alignment.center,
        child: const CircularProgressIndicator(color: AppColors.primary),
      );
    }
    return ClipRect(
      key: ValueKey(_cameraIndex),
      child: OverflowBox(
        alignment: Alignment.center,
        child: FittedBox(
          fit: BoxFit.cover,
          child: SizedBox(
            width: controller.value.previewSize?.height ?? 1,
            height: controller.value.previewSize?.width ?? 1,
            child: CameraPreview(controller),
          ),
        ),
      ),
    );
  }

  Widget _trayIcon(IconData icon, VoidCallback onTap) {
    return TapScale(
      onTap: onTap,
      child: Container(
        width: 40,
        height: 40,
        decoration: BoxDecoration(
          color: AppColors.primary,
          borderRadius: BorderRadius.circular(12),
          boxShadow: [
            BoxShadow(
                color: AppColors.primaryDeep.withValues(alpha: 0.5),
                offset: const Offset(4, 4),
                blurRadius: 9),
            BoxShadow(
                color: Colors.white.withValues(alpha: 0.7),
                offset: const Offset(-3, -3),
                blurRadius: 8),
          ],
        ),
        child: Icon(icon, color: AppColors.secondaryDeep, size: 18),
      ),
    );
  }

  Widget _captureButton() {
    return TapScale(
      onTap: _capture,
      child: Container(
        width: 68,
        height: 68,
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          color: AppColors.primary,
          boxShadow: [
            BoxShadow(
                color: AppColors.primaryDeep.withValues(alpha: 0.55),
                offset: const Offset(7, 7),
                blurRadius: 15),
            BoxShadow(
                color: Colors.white.withValues(alpha: 0.7),
                offset: const Offset(-6, -6),
                blurRadius: 14),
          ],
        ),
        child: Center(
          child: Container(
            width: 50,
            height: 50,
            decoration: const BoxDecoration(shape: BoxShape.circle, color: AppColors.canvas),
          ),
        ),
      ),
    );
  }
}

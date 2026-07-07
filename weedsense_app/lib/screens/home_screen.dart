import 'package:flutter/material.dart';
import 'package:model_viewer_plus/model_viewer_plus.dart';
import '../theme/app_theme.dart';
import '../widgets/glass_card.dart';
import '../widgets/tap_scale.dart';
import '../widgets/curvy_menu.dart';
import 'history_screen.dart';
import 'scan_screen.dart';
import 'summary_screen.dart';

class HomeScreen extends StatefulWidget {
  const HomeScreen({super.key});

  @override
  State<HomeScreen> createState() => _HomeScreenState();
}

class _HomeScreenState extends State<HomeScreen> {
  bool _menuOpen = false;

  static const _metrics = [
    (label: 'mAP50', value: '88.7%'),
    (label: 'Precision', value: '85.6%'),
    (label: 'Recall', value: '85.0%'),
    (label: 'F1 Score', value: '0.853'),
  ];

  void _openScan() {
    Navigator.of(context).push(MaterialPageRoute(builder: (_) => const ScanScreen()));
  }

  // Row for the hamburger button, and the centered title row beneath it.
  static const _iconRowHeight = 50.0;
  static const _titleRowHeight = 44.0;

  @override
  Widget build(BuildContext context) {
    // The physical camera cutout/notch still needs clearance even though the
    // status bar itself is hidden by SystemUiMode.immersiveSticky — viewPadding
    // reflects the display cutout regardless of system-bar visibility.
    final topSafeInset = MediaQuery.of(context).viewPadding.top.clamp(16.0, 60.0);
    final headerTotalHeight = topSafeInset + _iconRowHeight + _titleRowHeight;

    return Scaffold(
      backgroundColor: AppColors.canvas,
      body: LayoutBuilder(
        builder: (context, constraints) {
          final menuHeight = constraints.maxHeight * 0.5;
          final modelHeight = constraints.maxHeight * 0.55;
          return Stack(
            children: [
              Padding(
                padding: EdgeInsets.only(top: headerTotalHeight),
                child: Stack(
                  children: [
                    SingleChildScrollView(
                      padding: const EdgeInsets.fromLTRB(16, 0, 16, 100),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          _buildModelStage(modelHeight),
                          const SizedBox(height: 16),
                          GridView.count(
                            crossAxisCount: 2,
                            shrinkWrap: true,
                            physics: const NeverScrollableScrollPhysics(),
                            mainAxisSpacing: 12,
                            crossAxisSpacing: 12,
                            childAspectRatio: 1.7,
                            children: _metrics
                                .map((m) => GlassCard(
                                      child: Column(
                                        mainAxisAlignment: MainAxisAlignment.center,
                                        crossAxisAlignment: CrossAxisAlignment.start,
                                        children: [
                                          Text(m.value,
                                              style: AppTextStyles.mono.copyWith(fontSize: 22)),
                                          const SizedBox(height: 4),
                                          Text(m.label,
                                              style: AppTextStyles.bodySecondary
                                                  .copyWith(fontSize: 12)),
                                        ],
                                      ),
                                    ))
                                .toList(),
                          ),
                        ],
                      ),
                    ),
                    Positioned(
                      bottom: 16,
                      left: 0,
                      right: 0,
                      child: Center(child: _buildFab()),
                    ),
                  ],
                ),
              ),

              // Curvy menu covers from the very top down to half the screen
              // height; its own shortcuts sit below the header/title area.
              Positioned(
                top: 0,
                left: 0,
                right: 0,
                child: IgnorePointer(
                  ignoring: !_menuOpen,
                  child: CurvyMenu(
                    open: _menuOpen,
                    height: menuHeight,
                    topInset: headerTotalHeight - 20,
                    shortcuts: [
                      Shortcut(
                        icon: Icons.history_rounded,
                        label: 'History',
                        onTap: () {
                          setState(() => _menuOpen = false);
                          Navigator.of(context)
                              .push(MaterialPageRoute(builder: (_) => const HistoryScreen()));
                        },
                      ),
                      Shortcut(
                        icon: Icons.center_focus_strong_rounded,
                        label: 'Capture',
                        primary: true,
                        onTap: () {
                          setState(() => _menuOpen = false);
                          _openScan();
                        },
                      ),
                      Shortcut(
                        icon: Icons.bar_chart_rounded,
                        label: 'Summary',
                        onTap: () {
                          setState(() => _menuOpen = false);
                          Navigator.of(context)
                              .push(MaterialPageRoute(builder: (_) => const SummaryScreen()));
                        },
                      ),
                    ],
                  ),
                ),
              ),

              // Hamburger + centered title stay on top of the curvy menu so
              // they're always visible/tappable, positioned below the notch.
              Positioned(
                top: topSafeInset,
                left: 0,
                right: 0,
                child: _buildHeader(),
              ),
            ],
          );
        },
      ),
    );
  }

  Widget _buildHeader() {
    return SizedBox(
      height: _iconRowHeight + _titleRowHeight,
      child: Column(
        children: [
          SizedBox(
            height: _iconRowHeight,
            child: Padding(
              padding: const EdgeInsets.symmetric(horizontal: 18),
              child: Row(
                mainAxisAlignment: MainAxisAlignment.end,
                children: [
                  TapScale(
                    onTap: () => setState(() => _menuOpen = !_menuOpen),
                    child: Container(
                      width: 34,
                      height: 34,
                      decoration: BoxDecoration(
                        color: _menuOpen ? Colors.white.withValues(alpha: 0.18) : AppColors.secondary,
                        borderRadius: BorderRadius.circular(10),
                        border: _menuOpen
                            ? Border.all(color: Colors.white.withValues(alpha: 0.4))
                            : null,
                      ),
                      child: Icon(
                        _menuOpen ? Icons.close_rounded : Icons.menu_rounded,
                        color: Colors.white,
                        size: 18,
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          SizedBox(
            height: _titleRowHeight,
            child: Center(
              child: Row(
                mainAxisSize: MainAxisSize.min,
                children: [
                  Container(
                    width: 8,
                    height: 8,
                    decoration: const BoxDecoration(color: AppColors.primary, shape: BoxShape.circle),
                  ),
                  const SizedBox(width: 8),
                  Text(
                    'WeedSense',
                    style: AppTextStyles.h2.copyWith(
                      fontSize: 24,
                      color: _menuOpen ? Colors.white : AppColors.ink,
                    ),
                  ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }

  Widget _buildModelStage(double height) {
    // NOTE: model-viewer's orbit-drag gesture is captured by its whole
    // bounding box (it can't hit-test only the rendered mesh pixels), so we
    // keep this box close to the model's visual footprint rather than
    // full-bleed — that keeps drag-to-rotate scoped to roughly where the
    // plant actually is instead of the whole screen.
    return Center(
      child: SizedBox(
        height: height,
        width: height, // roughly square keeps the capture area close to the model
        child: const ModelViewer(
          backgroundColor: Colors.transparent,
          src: 'assets/models/cotton_plant.glb',
          alt: 'A 3D model of a cotton plant',
          autoRotate: true,
          autoRotateDelay: 1500,
          rotationPerSecond: '12deg',
          cameraControls: true,
          disableZoom: false,
        ),
      ),
    );
  }

  Widget _buildFab() {
    return TapScale(
      onTap: _openScan,
      child: Container(
        width: 62,
        height: 62,
        decoration: BoxDecoration(
          shape: BoxShape.circle,
          color: AppColors.primary,
          boxShadow: [
            BoxShadow(
              color: AppColors.primaryDeep.withValues(alpha: 0.55),
              offset: const Offset(6, 6),
              blurRadius: 14,
            ),
            BoxShadow(
              color: Colors.white.withValues(alpha: 0.65),
              offset: const Offset(-5, -5),
              blurRadius: 12,
            ),
            BoxShadow(color: AppColors.canvas, spreadRadius: 6),
          ],
        ),
        child: const Icon(Icons.center_focus_strong_rounded, color: AppColors.secondaryDeep),
      ),
    );
  }
}

import 'package:flutter/material.dart';
import '../theme/app_theme.dart';
import 'tap_scale.dart';

/// Wave-shaped clipper for the curvy menu panel — matches the hand-drawn
/// approved wireframe: a dark blob with an undulating trailing edge.
class _WaveClipper extends CustomClipper<Path> {
  @override
  Path getClip(Size size) {
    final w = size.width;
    final h = size.height;
    final path = Path()
      ..moveTo(0, 0)
      ..lineTo(w, 0)
      ..lineTo(w, h * 0.62)
      ..cubicTo(w * 0.83, h * 0.62, w * 0.80, h * 0.82, w * 0.64, h * 0.85)
      ..cubicTo(w * 0.48, h * 0.88, w * 0.42, h * 0.70, w * 0.25, h * 0.73)
      ..cubicTo(w * 0.12, h * 0.75, w * 0.06, h * 0.83, 0, h * 0.88)
      ..close();
    return path;
  }

  @override
  bool shouldReclip(covariant CustomClipper<Path> oldClipper) => false;
}

class Shortcut {
  final IconData icon;
  final String label;
  final bool primary;
  final VoidCallback onTap;

  const Shortcut({
    required this.icon,
    required this.label,
    required this.onTap,
    this.primary = false,
  });
}

/// The hamburger-triggered curvy overlay: a wavy dark-green shape holding
/// History / Capture / Summary shortcuts, animated in/out from the top of
/// the Home screen.
class CurvyMenu extends StatelessWidget {
  final bool open;
  final double height;
  final double topInset;
  final List<Shortcut> shortcuts;

  const CurvyMenu({
    super.key,
    required this.open,
    required this.shortcuts,
    this.height = 210,
    this.topInset = 0,
  });

  @override
  Widget build(BuildContext context) {
    return AnimatedSlide(
      duration: const Duration(milliseconds: 320),
      curve: Curves.easeOutCubic,
      offset: open ? Offset.zero : const Offset(0, -1),
      child: AnimatedOpacity(
        duration: const Duration(milliseconds: 220),
        opacity: open ? 1 : 0,
        child: SizedBox(
          height: height,
          width: double.infinity,
          child: Stack(
            children: [
              // Soft shadow layer beneath the wave edge.
              Positioned.fill(
                child: Transform.translate(
                  offset: const Offset(0, 8),
                  child: ClipPath(
                    clipper: _WaveClipper(),
                    child: Container(
                      color: AppColors.secondaryDeep.withValues(alpha: 0.35),
                    ),
                  ),
                ),
              ),
              Positioned.fill(
                child: ClipPath(
                  clipper: _WaveClipper(),
                  child: Container(color: AppColors.secondary),
                ),
              ),
              Positioned(
                top: topInset + 20,
                left: 0,
                right: 0,
                child: Row(
                  mainAxisAlignment: MainAxisAlignment.center,
                  children: [
                    for (final s in shortcuts) ...[
                      _ShortcutButton(shortcut: s),
                      if (s != shortcuts.last) const SizedBox(width: 26),
                    ],
                  ],
                ),
              ),
            ],
          ),
        ),
      ),
    );
  }
}

class _ShortcutButton extends StatelessWidget {
  final Shortcut shortcut;
  const _ShortcutButton({required this.shortcut});

  @override
  Widget build(BuildContext context) {
    final bg = shortcut.primary ? AppColors.primary : Colors.white.withValues(alpha: 0.14);
    final fg = shortcut.primary ? AppColors.secondaryDeep : Colors.white;

    return TapScale(
      onTap: shortcut.onTap,
      child: Column(
        mainAxisSize: MainAxisSize.min,
        children: [
          Container(
            width: 52,
            height: 52,
            decoration: BoxDecoration(
              shape: BoxShape.circle,
              color: bg,
              border: shortcut.primary
                  ? null
                  : Border.all(color: Colors.white.withValues(alpha: 0.28)),
              boxShadow: shortcut.primary
                  ? [
                      BoxShadow(
                        color: Colors.black.withValues(alpha: 0.3),
                        blurRadius: 12,
                        offset: const Offset(0, 6),
                      ),
                    ]
                  : null,
            ),
            child: Icon(shortcut.icon, color: fg, size: shortcut.primary ? 22 : 19),
          ),
          const SizedBox(height: 8),
          Text(
            shortcut.label,
            style: TextStyle(
              fontSize: 11,
              fontWeight: FontWeight.w600,
              color: shortcut.primary ? AppColors.secondaryDeep : Colors.white,
            ),
          ),
        ],
      ),
    );
  }
}

import 'package:flutter/material.dart';
import '../services/sound_service.dart';

/// Wraps any tappable widget with a press-down scale animation and the
/// shared click sound — drop this around buttons/cards/FABs instead of
/// GestureDetector so every interaction feels and sounds consistent.
class TapScale extends StatefulWidget {
  final Widget child;
  final VoidCallback? onTap;
  final double pressedScale;
  final bool playSound;

  const TapScale({
    super.key,
    required this.child,
    required this.onTap,
    this.pressedScale = 0.94,
    this.playSound = true,
  });

  @override
  State<TapScale> createState() => _TapScaleState();
}

class _TapScaleState extends State<TapScale> {
  bool _pressed = false;

  void _handleTap() {
    if (widget.playSound) {
      SoundService.instance.playButtonPress();
    }
    widget.onTap?.call();
  }

  @override
  Widget build(BuildContext context) {
    return GestureDetector(
      onTapDown: widget.onTap == null ? null : (_) => setState(() => _pressed = true),
      onTapUp: widget.onTap == null ? null : (_) => setState(() => _pressed = false),
      onTapCancel: widget.onTap == null ? null : () => setState(() => _pressed = false),
      onTap: widget.onTap == null ? null : _handleTap,
      child: AnimatedScale(
        scale: _pressed ? widget.pressedScale : 1.0,
        duration: const Duration(milliseconds: 100),
        curve: Curves.easeOut,
        child: widget.child,
      ),
    );
  }
}

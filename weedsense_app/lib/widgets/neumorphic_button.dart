import 'package:flutter/material.dart';
import '../theme/app_theme.dart';
import 'tap_scale.dart';

/// Neumorphic button — sage surface with a dual soft-shadow (dark + light)
/// that flattens on press, plus the shared tap-scale/sound feedback.
class NeumorphicButton extends StatefulWidget {
  final Widget child;
  final VoidCallback? onPressed;
  final EdgeInsetsGeometry padding;
  final BorderRadiusGeometry borderRadius;
  final Color background;

  const NeumorphicButton({
    super.key,
    required this.child,
    required this.onPressed,
    this.padding = const EdgeInsets.symmetric(horizontal: 24, vertical: 14),
    this.borderRadius = const BorderRadius.all(Radius.circular(12)),
    this.background = AppColors.primary,
  });

  @override
  State<NeumorphicButton> createState() => _NeumorphicButtonState();
}

class _NeumorphicButtonState extends State<NeumorphicButton> {
  bool _pressed = false;

  @override
  Widget build(BuildContext context) {
    final raisedShadows = [
      BoxShadow(
        color: AppColors.primaryDeep.withValues(alpha: 0.5),
        offset: const Offset(6, 6),
        blurRadius: 12,
      ),
      BoxShadow(
        color: Colors.white.withValues(alpha: 0.65),
        offset: const Offset(-5, -5),
        blurRadius: 11,
      ),
    ];

    return TapScale(
      onTap: widget.onPressed,
      child: GestureDetector(
        onTapDown: (_) => setState(() => _pressed = true),
        onTapUp: (_) => setState(() => _pressed = false),
        onTapCancel: () => setState(() => _pressed = false),
        child: AnimatedContainer(
          duration: const Duration(milliseconds: 120),
          padding: widget.padding,
          decoration: BoxDecoration(
            color: widget.background,
            borderRadius: widget.borderRadius,
            boxShadow: _pressed ? [] : raisedShadows,
          ),
          child: DefaultTextStyle(
            style: AppTextStyles.body.copyWith(
              fontWeight: FontWeight.w700,
              color: AppColors.secondaryDeep,
            ),
            child: widget.child,
          ),
        ),
      ),
    );
  }
}

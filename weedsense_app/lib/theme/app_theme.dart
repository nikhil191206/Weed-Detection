import 'package:flutter/material.dart';
import 'package:google_fonts/google_fonts.dart';

/// Design tokens for WeedSense AI — sage/forest palette approved in the
/// wireframe pitch (2026-07-04), replacing the earlier dark neon direction
/// from claude_context.md.
class AppColors {
  static const canvas = Color(0xFFEEF0E4);
  static const canvasLine = Color(0xFFD9DDC9);
  static const ink = Color(0xFF1F2A1A);
  static const inkSoft = Color(0xFF4D5A45);

  static const primary = Color(0xFFA3B18A);
  static const primaryDeep = Color(0xFF7F8F68);
  static const secondary = Color(0xFF3A5A40);
  static const secondaryDeep = Color(0xFF2A4230);

  static const good = Color(0xFF6B8F5E);
  static const warn = Color(0xFFC97B4A);

  static const glassFill = Color(0x1AFFFFFF); // rgba(255,255,255,0.10)
  static const glassBorder = Color(0x33FFFFFF); // rgba(255,255,255,0.20)
}

class AppTextStyles {
  // Ranade — bundled from assets/fonts (see pubspec.yaml), used for
  // headings/display text including the app name.
  static const _ranade = 'Ranade';

  static TextStyle h1 = const TextStyle(
    fontFamily: _ranade,
    fontSize: 40,
    fontWeight: FontWeight.w700,
    letterSpacing: -1,
    color: AppColors.ink,
  );

  static TextStyle h2 = const TextStyle(
    fontFamily: _ranade,
    fontSize: 28,
    fontWeight: FontWeight.w700,
    letterSpacing: -0.5,
    color: AppColors.ink,
  );

  static TextStyle h3 = const TextStyle(
    fontFamily: _ranade,
    fontSize: 20,
    fontWeight: FontWeight.w500,
    color: AppColors.ink,
  );

  static TextStyle body = GoogleFonts.inter(
    fontSize: 15,
    fontWeight: FontWeight.w400,
    height: 1.5,
    color: AppColors.ink,
  );

  static TextStyle bodySecondary = body.copyWith(color: AppColors.inkSoft);

  static TextStyle mono = GoogleFonts.robotoMono(
    fontWeight: FontWeight.w700,
    color: AppColors.secondaryDeep,
  );
}

ThemeData buildAppTheme() {
  return ThemeData(
    brightness: Brightness.light,
    scaffoldBackgroundColor: AppColors.canvas,
    fontFamily: GoogleFonts.inter().fontFamily,
    colorScheme: ColorScheme.light(
      primary: AppColors.primary,
      secondary: AppColors.secondary,
      surface: AppColors.canvas,
      error: AppColors.warn,
    ),
    textTheme: TextTheme(
      displayLarge: AppTextStyles.h1,
      headlineMedium: AppTextStyles.h2,
      headlineSmall: AppTextStyles.h3,
      bodyLarge: AppTextStyles.body,
    ),
  );
}

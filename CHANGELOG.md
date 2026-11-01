# Changelog

All notable changes to SpatioTemporal Labeler are documented in this file.

## Unreleased

### Added

### Changed

### Fixed

## 0.5.5 - 2026-11-02

### Added

- Import and save detached NRRD (`.nhdr`) sequences through file dialogs, drag and drop, and directory loading.

### Changed

### Fixed

- Keep bright voxels in threshold masks at 100% by using the complete image sequence's finite intensity range, preserving exact percentage endpoints, and avoiding automatic upper-bound clipping in brighter frames.
- Normalize NIfTI spatial units to mm for aligned image/label editing while preserving source units on save; validate scalar 3D/4D headers before reading voxel data. Added coverage for NIfTI-1/2, compressed/uncompressed files, spatial permutations/flips without mixing time, singleton axes, and temporal metadata round trips.

### Performance

- Reduce full-sequence streamline precomputation by avoiding unnecessary vector-field copies, mapping anatomical components directly, and submitting only nonempty seed slices to workers.
- Reuse in-plane segment coordinates during streamline projection and scan label bounds once per multisegment 3D rebuild, preserving trajectories and mesh geometry.
- Reuse exact image intensity ranges when switching loaded images and batch global threshold application across frames.
- Avoid rebuilding unchanged view titles, temporal axes and interpolation frame rows during navigation.
- Restrict per-label morphology and keyframe interpolation to occupied spatial regions with the required boundary padding, preserving voxel results.
- Add a reproducible performance audit on the 18-frame site sample with before/after timings and remaining bottlenecks.

## 0.5.4 - 2026-10-31

### Added

- Create a new label from an applied threshold mask through its right-click menu, filling background voxels across all frames while preserving existing labels, with one-step undo/redo.

### Changed

### Fixed

## 0.5.3 - 2026-10-29

### Added

### Changed

- Changed the project license from GPL-3.0-only to MIT.

### Fixed

### Performance

- Reuse label-color buffers and recolor only brush-affected regions in linked views.
- Reuse shared keyframe distance fields and avoid stacking per-label interpolation scores.
- Compute large planar streamline requests with bounded CPU processes while preserving cached geometry, cancellation and deterministic slice ordering.

## 0.5.2 - 2026-10-26

### Added

- Added selectable Flow, Turbo, Viridis, Plasma, Inferno, Magma and Grayscale colormaps shared by 2D and 3D streamlines, with a live color legend.
- Added a display-only Streamlines entry in the label list with visibility and right-click opacity, synchronized with the streamline panel without changing label voxels or saved label definitions.

### Changed

- Streamline controls now hide complete inactive rows, including Random counts/seeds, optional Grid caps, unused 2D controls, and mask-only settings. Random counts and Grid caps retain independent values.
- New streamline configurations use 200 steps per direction and a calibrated stop speed of 1 cm/s, matching autoflow; saved user parameters are retained.

### Performance

- Reused accepted endpoint samples, removed repeated interpolation-buffer setup, skipped empty masked planar slices and reduced lossless NPZ compression overhead. On the 18-frame site sample with fixed parameters, full computation/cache writing decreased from 69.37 s to 39.82 s; all 288 stored numeric arrays were bitwise identical.
- Streamline opacity updates now reuse cached 2D pictures instead of repainting their geometry.

### Fixed

## 0.5.1 - 2026-10-26

### Added

- Added distinct cached in-plane 2D streamlines and 3D slab projections, selectable seed masks and label values, optional trajectory confinement, and independent seed, integration-stop and display speed thresholds.
- Added Grid/Random seeding with default Grid intervals of three voxel widths per axis, optional count caps, larger seed ranges, RK4/directional integration, minimum trajectory length and turn-angle controls.

### Changed

- The interface now uses English only, removes language selectors, migrates legacy language preferences, and gives Streamlines its own curved-arrow toolbar icon.
- Grouped streamline controls into Inputs, Seeds, Trace, 2D and Display tabs with English parameter tooltips; mask edits and undo now invalidate stale streamline results.

### Fixed

## 0.5.0 - 2026-10-25

### Added

- Added live 2D/3D streamline overlays with selectable velocity inputs and anatomical directions, cancelable all-frame background computation, cached projections for every spatial slice, and persistent content-checked disk caches. Defaults follow the Segdata HF/AP/RL component convention.
- Streamline inputs retain source units by default and can be calibrated from cm/s, m/s, or phase radians with per-component VENC, accommodating the existing mixed preparation outputs.

### Changed

### Fixed

## 0.4.11 - 2026-10-18

### Added

- Added saved View Orientation settings for each 2D view and its previews, the 3D viewing/up directions, and anatomical axis arrows, with live preview and cancellation that restores the previous views.

### Changed

- X-Y, X-Z, and X-T views and their image previews now default to displaying patient left (L) on screen left and patient right (R) on screen right, with aligned label overlays and editing coordinates.

### Fixed

## 0.4.10 - 2026-10-10

### Added

### Changed

### Fixed

- Prevented Linux/Python 3.11 crashes caused by PySide6 6.12.0 by keeping Qt bindings below 6.12, and added the release's Linux/Python 3.11 combination to CI.

## 0.4.9 - 2026-10-10

### Added

- Added **All frames (current-frame threshold)**: spatial brush, eraser, contour, and scissors edits use the gesture's starting-frame threshold in every frame, with one-step undo and an optional configurable shortcut.

### Changed

### Fixed

## 0.4.8 - 2026-10-02

### Added

### Changed

- Brush and eraser gestures now snapshot only their editing plane instead of copying entire frames, reducing temporary memory use and stroke-start latency. Image loading also avoids rebuilding the preview strip twice per activation.
- Threshold-constrained 3D scissors now process one frame selection at a time instead of allocating selections for every frame before editing.

### Fixed

- Held time-navigation keys now keep the 3D labels updating while frames advance, and closing files releases cached 2D display buffers and 3D surface resources. Single-frame uint8 temporal views no longer retain closed image sequences through invalid Qt image buffers.

## 0.4.7 - 2026-09-15

### Added

### Changed

### Fixed

- Spatial slice navigation now wraps between the first and last slice, and held Up/Down keys continue stepping with auto-repeat just like time navigation.

## 0.4.6 - 2026-08-31

### Added

- K-created timeline flags are global across loaded image sequences; the interpolation dock now offers one combined frame list with cardiac phase markers and an Add current frame action.

### Changed

- Interpolation frame selection is presented as a single checked list; detected systole start, systolic peak, diastole start, and manual flags are selected by default.

### Fixed

## 0.4.5 - 2026-08-30

### Added

### Changed

### Fixed

- Frame-marker edits now support undo/redo, and the right-click menu can delete a marker as well as change its colour. Timeline markers are rendered as handle-aligned triangles without labels or stems; the initial cardiac frame now uses the detected systolic peak when available.
- Cardiac phase detection now uses the same whole-volume global signal as automatic frame selection, keeping the systolic peak marker and initial frame on one consistent metric.

## 0.4.4 - 2026-08-30

### Added

- Added named frame markers below the time slider. Detectable cardiac phases are marked automatically; `K` adds manual markers, clicking jumps to a frame, right-clicking changes marker colors, and checked markers can drive interpolation while `Add current frame` remains available.

### Changed

- Keyframe interpolation now shows a cancellable progress bar while calculating, then applies the completed result as one undoable edit.

### Fixed

## 0.4.3 - 2026-08-30

### Added

- Interpolation now accepts any number of user label keyframes. Add the frames you actually edited to the Interpolate panel; every span, including the cyclic tail, is filled while keyframes remain unchanged and the complete operation stays one undo step.

### Changed

### Fixed

## 0.4.2 - 2026-08-30

### Added

- Added configurable frame-label copy actions. `Ctrl+C`/`Ctrl+V` copy and paste all labels by default, while a scope menu can limit the operation to the active label; `Ctrl+Shift+Left` and `Ctrl+Shift+Right` copy adjacent frames into the current frame. All changes remain one sparse, undoable replacement.
- Added keyframe label interpolation using physical signed distance fields. Choose ordered start and end frames in the Interpolate dock, apply it to the active label or all labels, and undo the complete intermediate-frame edit as one operation.
- Time navigation now wraps at both ends, and keyframe interpolation follows the cyclic path across the time-axis boundary by default (with an option to disable it for non-periodic segments).
- Added automatic cardiac phase hints for loaded 4D image sequences. The temporal view marks estimated systole start, systolic peak, and diastole start; these are guidance only, so arbitrary user-selected label keyframes remain supported.

### Changed

### Fixed

## 0.4.1 - 2026-08-18

### Added

### Changed

- The strongest-signal frame is selected only when the first image is loaded; switching between loaded images now preserves the current RAS position and clamps only out-of-range coordinates.

### Performance

- Morphology operations now reuse cached connectivity and physical structuring elements across frames.
- Morphology now reports progress in a modal, cancellable dialog while keeping the calculation on the UI thread as requested.

### Fixed

## 0.4.0 - 2026-08-11

### Added

### Changed

- Updated project metadata and documentation to make the editor easier to discover for 3D/4D medical image segmentation, dynamic MRI, 4D flow MRI, NIfTI, and NRRD users.

### Removed

- Removed the keyframe label interpolation tool and its toolbar, dock, translations, and public editing helper.

### Fixed

## 0.3.9 - 2026-08-09

### Added

- The X-T, Y-T, and Z-T views now offer a persisted display-only time-axis stretch: use the header button or `V` to cycle 1x, 2x, and 4x for clearer inspection of coarse temporal data.

### Changed

### Fixed

- The no-op propagation message now identifies invalid, already-labeled, threshold-blocked, and other-label-blocked targets instead of looking like a failed action.

## 0.3.8 - 2026-08-03

### Added

- Temporal propagation now offers an inward-only mode that keeps later-frame matches within the source-stroke footprint, preventing a largest-frame vessel outline from drifting into adjacent vessels.

### Changed

- Inward-only temporal propagation is now enabled by default for new propagation strokes.

### Fixed

## 0.3.7 - 2026-08-03

### Added

- Added three mutually exclusive drawing modes: all frames with threshold, current frame without threshold, and all frames without threshold. Each mode can be checked or invoked temporarily while holding its configurable shortcut during a stroke.

### Changed

- The threshold-bypass shortcut no longer changes temporal-propagation range; propagation always uses its own panel settings.

### Fixed

## 0.3.6 - 2026-08-03

### Added

### Changed

- All value sliders, including threshold bounds, now use horizontal tracks.

### Fixed

- 3D time navigation now starts its fast background surface request during continuous slider dragging instead of waiting for the mouse to stop; the performance preview bypasses CPU smoothing, decimation, and normal recomputation.

## 0.3.5 - 2026-08-03

### Added

- Small-component removal now offers current-frame 3D, each-frame 3D, and whole-sequence 4D scopes. The 4D mode preserves components connected through adjacent time points and measures their accumulated spatial volume.

### Changed

- Temporal-propagation intensity-tolerance and maximum-displacement controls are horizontal again.
- 3D rendering now keeps one camera reference for every frame on the same spatial grid, has a dedicated persisted opacity control, and uses a fast mesh while navigating time before refining the final frame.

### Fixed

## 0.3.4 - 2026-08-03

### Added

### Changed

- Temporal propagation now favors smooth physical motion between frames and rejects abrupt motion changes, reducing jumps to tightly adjacent vessels.

### Fixed

## 0.3.3 - 2026-08-02

### Added

### Changed

- Temporal propagation now compares raw image intensities without P1/P99 normalization; its tolerance control uses the active image's raw intensity range, and maximum inter-frame displacement has a high-resolution millimeter control.
- Tag-triggered releases now create private GitHub Release drafts instead of publishing notifications.

### Fixed

## 0.3.2 - 2026-08-02

### Added

- Added stroke-seeded temporal label propagation with a live uncommitted brush preview, label barriers, optional replacement, and atomic undo/redo.
### Changed

- Removed the temporal image-matching brush workflow.
- Percentage threshold bounds and region-grow tolerance now use vertical high-resolution sliders with fine numeric adjustment.
- Vertical threshold and region-grow slider tracks now expand to use the available dock-panel height while keeping their numeric inputs compact.
- Temporal propagation now matches each source voxel only into the immediately adjacent frame, with a configurable physical displacement window and intensity-change limit; it has no within-frame growth and stops after an unmatched frame.
- Temporal propagation now attempts every frame by default; a bounded per-side frame range remains available when needed.
- Region-grow brush previews and submitted stroke seeds now respect the threshold selection captured when the stroke starts, unless bypass is held.
### Fixed

- Corrected the tiny-range threshold regression test to use the slider's hundredths-of-a-percent scale.

## 0.3.1 - 2026-08-01

### Added

### Changed

### Fixed

## 0.3.0 - 2026-07-31

### Added

### Changed

- 4D image sequences now initially display their strongest aggregate-signal frame instead of the middle frame, using finite absolute voxel intensities with stable earliest-frame tie breaking.

### Fixed

- Unified spatial editing scope so checked all-frame editing consistently covers every frame for brushes, contours, and 2D/3D scissors operations.

## 0.2.10 - 2026-07-24

### Added

- Other-image previews now show RAS-mapped locator lines and the active label overlay, including nearest-neighbor alignment across different voxel grids.

### Changed

- Other-image previews now cache unchanged grayscale slices, label uploads, and voxel-grid mappings so cursor and label updates avoid redundant rendering work.

### Fixed

- Eraser strokes, including right-drag temporary erasing and temporal/all-frame edits, now clear only the selected label and preserve overlapping labels with other values.

## 0.2.9 - 2026-07-23

### Added

- Labels now receive a broad default color sequence that avoids short-palette repetition, and double-clicking a label row opens a color picker that updates both 2D overlays and 3D surfaces.

### Changed

### Fixed

## 0.2.8 - 2026-07-21

### Changed

- Other-image previews now match the main slice view's RAS orientation and physical aspect ratio, and map the active cursor through RAS coordinates when voxel grids differ.
- Applied threshold masks now persist across active-image switches, remain active on compatible grids, and remain available for restoration after returning from an incompatible grid.
- Brush updates avoid duplicate release samples and restrict threshold checks to the brush footprint to reduce interaction latency without changing label results.

## 0.2.7 - 2026-07-20

### Changed

- Update application for 0.2.7

## 0.2.6 - 2026-07-17

### Changed

- Update application for 0.2.6

## 0.2.5 - 2026-07-17

### Changed

- Update application for 0.2.5

## 0.2.4 - 2026-07-17

### Changed

- Update application for 0.2.4

## 0.2.3 - 2026-07-17

### Changed

- Update application for 0.2.3

## 0.2.2 - 2026-07-17

### Changed

- Update application for 0.2.2

## 0.2.1 - 2026-07-17

### Changed

- Update application for 0.2.1

## 0.2.0 - 2026-07-17

### Added

- Immediate scissors-lasso editing in 2D slices and the 3D view, with erase and label-replacement operations, implicit dashed closure, automatic overlay clearing, and all-time-frame support.
- Per-label opacity controls in label-row context menus and a persistent global label opacity control.

### Changed

- Threshold candidates are now materialized with Apply as a single replaceable `Threshold mask` entry whose checkbox and deletion control the editing constraint.
- 3D camera rotation now uses Alt+left drag so unmodified left drag is reserved for scissors-lasso editing.

## 0.1.6 - 2026-07-17

### Added

- Draggable triangular handles at both visible ends of each spatial locator line for fast linked X/Y/Z slice navigation.

### Fixed

- 3D camera interaction now keeps a padded clipping range around every visible label segment, preventing rotated surfaces from disappearing or exposing clipped interiors.

## 0.1.5 - 2026-07-16

### Added

- Selectable X-Y/X-Z/Y-Z/X-T/Y-T/Z-T planes for other-image previews, with automatic plane following during Shift-location.
- Persistent 3D rendering controls for clinical, matte, and glossy styles, lighting, surface smoothing, and detail level.

### Changed

- Middle-button dragging now adjusts window width horizontally and window level vertically; Shift+left drag remains the 2D pan gesture.
- Threshold lower and upper controls now use percentages mapped into the image's real intensity range.
- Time navigation coalesces complete visible-label 3D updates to the latest requested frame with adaptive throttling.

### Performance

- Window level/width changes update only grayscale levels instead of rebuilding slices and overlays.
- 3D cursor rendering is coalesced, threshold previews use per-frame caches, and spatial threshold operations calculate only affected frames.

## 0.1.0 - 2026-07-15

### Added

- 3D/4D NIfTI and NRRD loading with metadata-preserving save and drag-and-drop classification.
- Linked X-Y, X-Z, Y-Z, and selectable X-T/Y-T/Z-T editing views.
- Multilabel 3D surface rendering with progressive time-slider updates.
- Brush, eraser, closed-contour fill, physical footprints, and linked positioning.
- Sparse undo/redo and optional all-time-frame spatial editing.
- Multiple image and label sequences, collapsible previews, and unified import classification.
- Per-label morphology for small-component removal, hole filling, opening, and closing.
- Physical-unit morphology parameters: component volumes use `mm³`, and opening/closing radii use `mm` with anisotropic spacing.
- Signed-distance label interpolation between user-selected keyframes, recorded as one undoable edit.
- 3D label mapping onto 4D images, with all-frame replication by default or placement in one selected frame.
- Threshold masks with live preview, manual and automatic methods, and a held bypass shortcut.
- Window level/width controls and label picking.
- 2D zoom, pan, reset, full-panel maximize, and per-axis locator colors.
- Middle-button panning in every editable 2D view.
- Continuous brush and eraser gestures now update all four visible 2D label overlays in real time while rebuilding 3D surfaces only after release.
- The 3D camera now uses timer-free trackball interaction to prevent unintended continuous rotation.
- Each label now renders through an independent padded, closed, smoothed, decimated surface actor.
- Persistent label metadata for NRRD and NIfTI.
- A film-strip application icon for Linux and Windows packages.
- English and Simplified Chinese interfaces.
- Linux, Windows, wheel, and source-distribution release automation.

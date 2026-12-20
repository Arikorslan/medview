# Slice-focused workspace

The main 2D viewer, segmentation workspace and MPR workstation now start with their side panels collapsed. Use the icon rail's folder button to reopen the study browser. In Segmentation, use the left-panel icon for tools/AI and the right-panel icon for segments, statistics and export. In MPR, use the right-panel icon for reconstruction and other properties. Hover over icons for tooltips.

The top-left menu icon opens the existing application menus. The left rail switches between 2D, MPR and Segmentation without duplicating a tab strip. Measurement tools are grouped into a dropdown, and the MPR workspace has grouped presets and a window/level popover. Existing actions, shortcuts, segmentation modes and panel controls remain available.

The slice area depends on screen size, operating-system scaling, and which panels are open. In an offscreen 1600×900 main-window test the 2D viewport occupied approximately 87% of the window; a standalone 1500×800 segmentation workspace's view container occupied approximately 95%. These are layout measurements, not a guarantee for every display. On narrow screens, opening panels reduces the image area.

Full automated suite: 192 passed, 28 warnings. Windows visual verification remains recommended. No clinical or GPU rendering validation is implied.

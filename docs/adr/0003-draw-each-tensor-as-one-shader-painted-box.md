# Draw each tensor as one shader-painted box

A run shows about 270 tensors holding over half a million cells. We draw each tensor as a single box in three.js whose fragment shader paints the cell grid from a small colour texture (`src/scene/blockMaterial.ts`), so a block costs twelve triangles whatever its size. Colours are decided on the CPU when the layout is built; the shader only handles gaps, reveal, dimming and hover.

One cube per cell, even instanced, would mean millions of triangles and would not survive a laptop without a discrete GPU. A hand-written WebGL engine, which is what `llm-viz` has, would cost weeks for no visible gain here. Labels are HTML positioned over the canvas each frame, which keeps text sharp at every zoom and avoids a font-atlas pipeline.

## Consequences

- Cells have no geometry of their own. Anything per-cell (a cell that lifts, an arrow from one cell to another) has to be done in the shader or with an extra mesh.
- The interface is plain TypeScript and DOM with no UI framework. The page has one sidebar and one card; a framework would be the larger part of the bundle.

use crate::{FontId, GlyphId, Pixels, PlatformTextSystem, Point, SharedString, Size, point, px};
use gpui_util::collections::FxHashMap;
use smallvec::SmallVec;
use std::{
    borrow::Borrow,
    cell::RefCell,
    cmp,
    hash::{Hash, Hasher},
    ops::Range,
    sync::{
        Arc, Weak,
        atomic::{AtomicUsize, Ordering},
    },
};

use super::LineWrapper;

/// A laid out and styled line of text
#[derive(Default, Debug)]
pub struct LineLayout {
    /// The font size for this line
    pub font_size: Pixels,
    /// The width of the line
    pub width: Pixels,
    /// The ascent of the line
    pub ascent: Pixels,
    /// The descent of the line
    pub descent: Pixels,
    /// The shaped runs that make up this line
    pub runs: Vec<ShapedRun>,
    /// The length of the line in utf-8 bytes
    pub len: usize,
}

/// A run of text that has been shaped .
#[derive(Debug, Clone)]
pub struct ShapedRun {
    /// The font id for this run
    pub font_id: FontId,
    /// The glyphs that make up this run
    pub glyphs: ShapedGlyphs,
}

/// Glyphs in paint order, with the order of their source byte indices recorded.
#[derive(Clone, Debug, Default)]
pub struct ShapedGlyphs {
    glyphs: Vec<ShapedGlyph>,
    order: GlyphIndexOrder,
}

/// Order of source byte indices when visiting glyphs in paint order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum GlyphIndexOrder {
    /// The sequence is empty or all indices are equal.
    #[default]
    Constant,
    /// Indices never decrease, and at least one pair increases.
    Ascending,
    /// Indices never increase, and at least one pair decreases.
    Descending,
    /// Indices both increase and decrease.
    Unordered,
}

impl GlyphIndexOrder {
    fn between(first: usize, second: usize) -> Self {
        match first.cmp(&second) {
            cmp::Ordering::Less => Self::Ascending,
            cmp::Ordering::Equal => Self::Constant,
            cmp::Ordering::Greater => Self::Descending,
        }
    }

    fn combine(self, other: Self) -> Self {
        use GlyphIndexOrder::{Ascending, Constant, Descending, Unordered};
        match (self, other) {
            (Constant, order) | (order, Constant) => order,
            (Ascending, Ascending) => Ascending,
            (Descending, Descending) => Descending,
            (Ascending, Descending | Unordered)
            | (Descending, Ascending | Unordered)
            | (Unordered, Ascending | Descending | Unordered) => Unordered,
        }
    }
}

impl ShapedGlyphs {
    /// Reuse a glyph buffer, scanning its indices in paint order to classify their order.
    pub fn from_vec(glyphs: Vec<ShapedGlyph>) -> Self {
        let mut order = GlyphIndexOrder::Constant;
        for pair in glyphs.windows(2) {
            order = order.combine(GlyphIndexOrder::between(pair[0].index, pair[1].index));
            if order == GlyphIndexOrder::Unordered {
                break;
            }
        }
        Self { glyphs, order }
    }

    /// Create an empty sequence with room for at least `capacity` glyphs.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            glyphs: Vec::with_capacity(capacity),
            order: GlyphIndexOrder::Constant,
        }
    }

    /// Recover the glyph buffer for edits that may change its order.
    pub fn into_vec(self) -> Vec<ShapedGlyph> {
        self.glyphs
    }

    pub(crate) fn positions_mut(&mut self) -> impl Iterator<Item = &mut Point<Pixels>> {
        self.glyphs.iter_mut().map(|glyph| &mut glyph.position)
    }

    /// Append a glyph in paint order.
    pub fn push(&mut self, glyph: ShapedGlyph) {
        if let Some(last) = self.last() {
            self.order = self
                .order
                .combine(GlyphIndexOrder::between(last.index, glyph.index));
        }
        self.glyphs.push(glyph);
    }

    /// Move another sequence of glyphs onto the end of this one.
    pub fn append(&mut self, other: &mut Self) {
        if let (Some(last), Some(first)) = (self.last(), other.first()) {
            self.order = self
                .order
                .combine(GlyphIndexOrder::between(last.index, first.index));
        }
        self.order = self.order.combine(std::mem::take(&mut other.order));
        self.glyphs.append(&mut other.glyphs);
    }

    /// Move a segment's glyphs into the coordinate space of its containing line.
    pub fn translate(&mut self, text_offset: usize, x_offset: Pixels) {
        for glyph in &mut self.glyphs {
            glyph.index += text_offset;
            glyph.position.x += x_offset;
        }
    }

    fn split_at_index(&self, byte_index: usize, x_offset: Pixels) -> (Self, Self) {
        let rebase = |glyph: &ShapedGlyph| ShapedGlyph {
            index: glyph.index - byte_index,
            position: point(glyph.position.x - x_offset, glyph.position.y),
            ..*glyph
        };
        let (left, right) = match self.order {
            GlyphIndexOrder::Constant | GlyphIndexOrder::Ascending => {
                self.split_at(self.partition_point(|glyph| glyph.index < byte_index))
            }
            GlyphIndexOrder::Descending => {
                let (right, left) =
                    self.split_at(self.partition_point(|glyph| glyph.index >= byte_index));
                (left, right)
            }
            GlyphIndexOrder::Unordered => {
                let mut left = Self::default();
                let mut right = Self::default();
                for glyph in self.iter() {
                    if glyph.index < byte_index {
                        left.push(glyph.clone());
                    } else {
                        right.push(rebase(glyph));
                    }
                }
                return (left, right);
            }
        };
        let order = |slice: &[ShapedGlyph]| {
            if slice.first().map(|g| g.index) == slice.last().map(|g| g.index) {
                GlyphIndexOrder::Constant
            } else {
                self.order
            }
        };
        (
            Self {
                glyphs: left.to_vec(),
                order: order(left),
            },
            Self {
                glyphs: right.iter().map(rebase).collect(),
                order: order(right),
            },
        )
    }
}

impl std::ops::Deref for ShapedGlyphs {
    type Target = [ShapedGlyph];

    fn deref(&self) -> &Self::Target {
        &self.glyphs
    }
}

impl FromIterator<ShapedGlyph> for ShapedGlyphs {
    fn from_iter<T: IntoIterator<Item = ShapedGlyph>>(iter: T) -> Self {
        let iter = iter.into_iter();
        let mut result = Self::with_capacity(iter.size_hint().0);
        for glyph in iter {
            result.push(glyph);
        }
        result
    }
}

impl<'a> IntoIterator for &'a ShapedGlyphs {
    type Item = &'a ShapedGlyph;
    type IntoIter = std::slice::Iter<'a, ShapedGlyph>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for ShapedGlyphs {
    type Item = ShapedGlyph;
    type IntoIter = std::vec::IntoIter<ShapedGlyph>;

    fn into_iter(self) -> Self::IntoIter {
        self.glyphs.into_iter()
    }
}

/// A single glyph, ready to paint.
#[derive(Clone, Debug)]
pub struct ShapedGlyph {
    /// The ID for this glyph, as determined by the text system.
    pub id: GlyphId,

    /// The position of this glyph in its containing line.
    pub position: Point<Pixels>,

    /// The index of this glyph in the original text.
    pub index: usize,

    /// Whether this glyph is an emoji
    pub is_emoji: bool,
}

impl LineLayout {
    /// The index for the character at the given x coordinate
    pub fn index_for_x(&self, x: Pixels) -> Option<usize> {
        if x >= self.width {
            None
        } else {
            for run in self.runs.iter().rev() {
                for glyph in run.glyphs.iter().rev() {
                    if glyph.position.x <= x {
                        return Some(glyph.index);
                    }
                }
            }
            Some(0)
        }
    }

    /// closest_index_for_x returns the character boundary closest to the given x coordinate
    /// (e.g. to handle aligning up/down arrow keys)
    pub fn closest_index_for_x(&self, x: Pixels) -> usize {
        let mut prev_index = 0;
        let mut prev_x = px(0.);

        for run in self.runs.iter() {
            for glyph in run.glyphs.iter() {
                if glyph.position.x >= x {
                    if glyph.position.x - x < x - prev_x {
                        return glyph.index;
                    } else {
                        return prev_index;
                    }
                }
                prev_index = glyph.index;
                prev_x = glyph.position.x;
            }
        }

        if self.len == 1 {
            if x > self.width / 2. {
                return 1;
            } else {
                return 0;
            }
        }

        self.len
    }

    /// The x position of the character at the given index
    pub fn x_for_index(&self, index: usize) -> Pixels {
        for run in &self.runs {
            for glyph in &run.glyphs {
                if glyph.index >= index {
                    return glyph.position.x;
                }
            }
        }
        self.width
    }

    /// The corresponding Font at the given index
    pub fn font_id_for_index(&self, index: usize) -> Option<FontId> {
        for run in &self.runs {
            for glyph in &run.glyphs {
                if glyph.index >= index {
                    return Some(run.font_id);
                }
            }
        }
        None
    }

    /// Split this layout at a byte index, returning `(prefix, suffix)`.
    ///
    /// - `prefix` contains glyphs for bytes `[0, byte_index)` with original positions.
    ///   Its width equals the x-advance up to the split point.
    /// - `suffix` contains glyphs for bytes `[byte_index, len)` with positions
    ///   shifted left so the first glyph starts at x=0, and byte indices rebased to 0.
    /// - `font_size`, `ascent`, and `descent` are copied to both halves.
    pub fn split_at(&self, byte_index: usize) -> (LineLayout, LineLayout) {
        let x_offset = self.x_for_index(byte_index);

        // Partition glyph runs. A single run may contribute glyphs to both halves.
        let mut left_runs = Vec::new();
        let mut right_runs = Vec::new();

        for run in &self.runs {
            let (left_glyphs, right_glyphs) = run.glyphs.split_at_index(byte_index, x_offset);

            if !left_glyphs.is_empty() {
                left_runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: left_glyphs,
                });
            }

            if !right_glyphs.is_empty() {
                right_runs.push(ShapedRun {
                    font_id: run.font_id,
                    glyphs: right_glyphs,
                });
            }
        }

        let left = LineLayout {
            font_size: self.font_size,
            width: x_offset,
            ascent: self.ascent,
            descent: self.descent,
            runs: left_runs,
            len: byte_index,
        };

        let right = LineLayout {
            font_size: self.font_size,
            width: self.width - x_offset,
            ascent: self.ascent,
            descent: self.descent,
            runs: right_runs,
            len: self.len - byte_index,
        };

        (left, right)
    }

    #[cfg(test)]
    fn compute_wrap_boundaries(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
        scratch: &mut WrapScratch,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let WrapScratch {
            glyph_starts,
            break_indices,
            glyphs,
            ..
        } = scratch;
        self.wrap_break_indices(
            text,
            LineWrapper::break_indices(text),
            glyph_starts,
            break_indices,
        );
        self.wrap_boundaries(text, wrap_width, max_lines, break_indices, glyphs)
    }

    /// The line break opportunities in `text` at which this layout can be wrapped, out of all
    /// those in the text, `text_breaks`. They depend only on the text and on where its glyphs
    /// start, not on the wrap width.
    fn wrap_break_indices(
        &self,
        text: &str,
        text_breaks: impl Iterator<Item = usize>,
        glyph_starts: &mut Vec<u64>,
        break_indices: &mut Vec<usize>,
    ) {
        // Shaping can combine characters across a line break opportunity, so we ignore those
        // break opportunities that would separate them.
        glyph_starts.clear();
        glyph_starts.resize(text.len() / 64 + 1, 0);
        for run in &self.runs {
            for glyph in &run.glyphs {
                let index = glyph.index;
                let word = index / 64;
                if word >= glyph_starts.len() {
                    glyph_starts.resize(word + 1, 0);
                }
                glyph_starts[word] |= 1 << (index % 64);
            }
        }
        break_indices.clear();
        break_indices.extend(text_breaks.filter(|&index| {
            glyph_starts
                .get(index / 64)
                .is_some_and(|word| word & (1 << (index % 64)) != 0)
        }));
    }

    /// Where this layout wraps at `wrap_width`, given its [`Self::wrap_break_indices`].
    fn wrap_boundaries(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
        break_indices: &[usize],
        glyphs: &mut Vec<WrapGlyph>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        self.resume_wrap(
            text,
            wrap_width,
            max_lines,
            break_indices,
            glyphs,
            None,
            &mut SmallVec::new(),
        )
    }

    /// [`Self::wrap_boundaries`], going on from `resume` with its boundaries when given, and
    /// noting in `resumes` where it could go on from after the last rows it wraps.
    fn resume_wrap(
        &self,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
        break_indices: &[usize],
        glyphs: &mut Vec<WrapGlyph>,
        resume: Option<(&[WrapBoundary], &WrapResume)>,
        resumes: &mut SmallVec<[WrapResume; 2]>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let mut boundaries = SmallVec::new();
        let mut current_segment: Option<Range<usize>> = None;
        let mut last_candidate_ix = None;
        let mut last_candidate_x = px(0.);
        let mut last_boundary = WrapBoundary {
            run_ix: 0,
            glyph_ix: 0,
        };
        let mut last_boundary_x = px(0.);
        let mut read_up_to = 0;
        let mut start = WrapBoundary {
            run_ix: 0,
            glyph_ix: 0,
        };
        // A boundary was just found, and the glyph it was found at is done with.
        if let Some((resumed_boundaries, resume)) = resume {
            boundaries.extend_from_slice(&resumed_boundaries[..resume.boundaries]);
            current_segment = resume.current_segment.clone();
            last_boundary = resume.last_boundary;
            last_boundary_x = resume.last_boundary_x;
            read_up_to = resume.read_up_to;
            start = resume.next;
        }
        resumes.clear();
        glyphs.clear();
        for (run_ix, run) in self.runs.iter().enumerate().skip(start.run_ix) {
            let first_glyph_ix = if run_ix == start.run_ix {
                start.glyph_ix
            } else {
                0
            };
            for (glyph_ix, glyph) in run.glyphs.iter().enumerate().skip(first_glyph_ix) {
                // Glyphs of one cluster share a source index: only the first is a candidate.
                if glyphs.last().is_none_or(|last| last.index != glyph.index) {
                    glyphs.push(WrapGlyph {
                        boundary: WrapBoundary { run_ix, glyph_ix },
                        index: glyph.index,
                        x: glyph.position.x,
                    });
                }
            }
        }

        for (position, &WrapGlyph { boundary, index, x }) in glyphs.iter().enumerate() {
            let byte = text.as_bytes()[index];
            if byte == b'\n' {
                continue;
            }

            if byte != b' '
                && current_segment
                    .as_ref()
                    .is_none_or(|segment| !segment.contains(&index))
            {
                // Detect transitions between line-break segments rather than matching glyph
                // indices directly, to accommodate RTL text. Workaround for the lack of complete
                // UAX #9 support.
                let segment = break_indices.partition_point(|break_index| *break_index <= index);
                if current_segment.is_some() {
                    last_candidate_ix = Some(boundary);
                    last_candidate_x = x;
                }
                let start = segment
                    .checked_sub(1)
                    .and_then(|previous| break_indices.get(previous))
                    .copied()
                    .unwrap_or(0);
                let end = break_indices.get(segment).copied().unwrap_or(text.len());
                read_up_to = read_up_to.max(end);
                current_segment = Some(start..end);
            }

            let next = glyphs.get(position + 1);
            let next_x = next.map_or(self.width, |next| next.x);
            let width = next_x - last_boundary_x;

            if width > wrap_width && boundary > last_boundary {
                // When used line_clamp, we should limit the number of lines.
                if let Some(max_lines) = max_lines
                    && boundaries.len() >= max_lines.saturating_sub(1)
                {
                    break;
                }

                if let Some(last_candidate_ix) = last_candidate_ix.take() {
                    last_boundary = last_candidate_ix;
                    last_boundary_x = last_candidate_x;
                } else {
                    last_boundary = boundary;
                    last_boundary_x = x;
                }
                boundaries.push(last_boundary);

                if let Some(next) = next {
                    if resumes.len() == resumes.inline_size() {
                        resumes.remove(0);
                    }
                    resumes.push(WrapResume {
                        boundaries: boundaries.len(),
                        next: next.boundary,
                        last_boundary,
                        last_boundary_x,
                        current_segment: current_segment.clone(),
                        read_up_to: read_up_to.max(next.index),
                    });
                }
            }
        }

        boundaries
    }

    /// Whether this layout and `previous` have the same glyphs, at the same places, up to the
    /// first that starts after `bound` in the text, which in both starts after `bound`, and
    /// the glyphs of both never go back in the text.
    ///
    /// Then wrapping this layout from a [`WrapResume`] that wrapping `previous` noted, whose
    /// `read_up_to` is at most `bound`, finds the boundaries that wrapping it from the start
    /// does, when this layout's text starts with `previous`'s text up to `bound` and has the
    /// same line break opportunities up to there. Up to the resume, the walk read the source
    /// index and x of the glyphs up to `next`, the text at those indices, and the break
    /// opportunities up to `read_up_to`, which also depend on where glyphs start. The glyphs
    /// up to `next` start at or before `read_up_to`, since the glyphs go forward.
    fn same_glyphs_up_to(&self, previous: &LineLayout, bound: usize) -> bool {
        if !self.glyphs_go_forward() || !previous.glyphs_go_forward() {
            return false;
        }
        let mut new_runs = self.runs.iter();
        for old_run in &previous.runs {
            let Some(new_run) = new_runs.next() else {
                return old_run
                    .glyphs
                    .first()
                    .is_none_or(|glyph| glyph.index > bound);
            };
            for (old, new) in old_run.glyphs.iter().zip(new_run.glyphs.iter()) {
                if old.index > bound {
                    return new.index > bound;
                }
                if old.index != new.index
                    || old.position.x.0.to_bits() != new.position.x.0.to_bits()
                {
                    return false;
                }
            }
            // A run ended in one of the layouts: the other's must end with it.
            match old_run.glyphs.len().cmp(&new_run.glyphs.len()) {
                cmp::Ordering::Equal => {}
                cmp::Ordering::Less => {
                    return new_run.glyphs[old_run.glyphs.len()].index > bound
                        && previous.glyph_after_run_starts_after(old_run, bound);
                }
                cmp::Ordering::Greater => {
                    return old_run.glyphs[new_run.glyphs.len()].index > bound
                        && self.glyph_after_run_starts_after(new_run, bound);
                }
            }
        }
        new_runs.all(|run| run.glyphs.first().is_none_or(|glyph| glyph.index > bound))
    }

    /// Whether the glyph after the last of `run`, one of this layout's runs, starts after
    /// `bound` in the text, or there is none.
    fn glyph_after_run_starts_after(&self, run: &ShapedRun, bound: usize) -> bool {
        let run_ix = self
            .runs
            .iter()
            .position(|other| std::ptr::eq(other, run))
            .unwrap_or(self.runs.len());
        self.runs[run_ix + 1..]
            .iter()
            .find_map(|run| run.glyphs.first())
            .is_none_or(|glyph| glyph.index > bound)
    }

    /// Whether the glyphs never go back in the text from one to the next.
    fn glyphs_go_forward(&self) -> bool {
        let mut last_index = 0;
        self.runs.iter().all(|run| {
            let forward = matches!(
                run.glyphs.order,
                GlyphIndexOrder::Constant | GlyphIndexOrder::Ascending
            ) && run
                .glyphs
                .first()
                .is_none_or(|glyph| glyph.index >= last_index);
            if let Some(last) = run.glyphs.last() {
                last_index = last.index;
            }
            forward
        })
    }
}

/// The state of [`LineLayout::resume_wrap`] right after it wrapped a row, from which it can go
/// on wrapping a layout that has [`LineLayout::same_glyphs_up_to`] its `read_up_to` as the
/// one it was wrapping.
#[derive(Clone, Debug)]
struct WrapResume {
    /// How many boundaries were found, the row's last.
    boundaries: usize,
    /// The glyph the walk goes on with.
    next: WrapBoundary,
    last_boundary: WrapBoundary,
    last_boundary_x: Pixels,
    current_segment: Option<Range<usize>>,
    /// The text offset up to which the walk read glyphs and line break opportunities.
    read_up_to: usize,
}

/// A line of text that has been wrapped to fit a given width
#[derive(Default, Debug)]
pub struct WrappedLineLayout {
    /// The line layout, pre-wrapping.
    pub unwrapped_layout: Arc<LineLayout>,

    /// The boundaries at which the line was wrapped
    pub wrap_boundaries: SmallVec<[WrapBoundary; 1]>,

    /// The width of the line, if it was wrapped
    pub wrap_width: Option<Pixels>,
}

/// A boundary at which a line was wrapped
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct WrapBoundary {
    /// The index in the run just before the line was wrapped
    pub run_ix: usize,
    /// The index of the glyph just before the line was wrapped
    pub glyph_ix: usize,
}

impl WrappedLineLayout {
    /// The length of the underlying text, in utf8 bytes.
    pub fn len(&self) -> usize {
        self.unwrapped_layout.len
    }

    /// The width of this line, in pixels, whether or not it was wrapped.
    pub fn width(&self) -> Pixels {
        self.wrap_width
            .unwrap_or(Pixels::MAX)
            .min(self.unwrapped_layout.width)
    }

    /// The size of the whole wrapped text, for the given line_height.
    /// can span multiple lines if there are multiple wrap boundaries.
    pub fn size(&self, line_height: Pixels) -> Size<Pixels> {
        Size {
            width: self.width(),
            height: line_height * (self.wrap_boundaries.len() + 1),
        }
    }

    /// The ascent of a line in this layout
    pub fn ascent(&self) -> Pixels {
        self.unwrapped_layout.ascent
    }

    /// The descent of a line in this layout
    pub fn descent(&self) -> Pixels {
        self.unwrapped_layout.descent
    }

    /// The wrap boundaries in this layout
    pub fn wrap_boundaries(&self) -> &[WrapBoundary] {
        &self.wrap_boundaries
    }

    /// The font size of this layout
    pub fn font_size(&self) -> Pixels {
        self.unwrapped_layout.font_size
    }

    /// The runs in this layout, sans wrapping
    pub fn runs(&self) -> &[ShapedRun] {
        &self.unwrapped_layout.runs
    }

    /// The index corresponding to a given position in this layout for the given line height.
    ///
    /// See also [`Self::closest_index_for_position`].
    pub fn index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self._index_for_position(position, line_height, false)
    }

    /// The closest index to a given position in this layout for the given line height.
    ///
    /// Closest means the character boundary closest to the given position.
    ///
    /// See also [`LineLayout::closest_index_for_x`].
    pub fn closest_index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
    ) -> Result<usize, usize> {
        self._index_for_position(position, line_height, true)
    }

    fn _index_for_position(
        &self,
        position: Point<Pixels>,
        line_height: Pixels,
        closest: bool,
    ) -> Result<usize, usize> {
        let wrapped_line_ix = (position.y / line_height) as usize;

        let wrapped_line_start_index;
        let wrapped_line_start_x;
        if wrapped_line_ix > 0 {
            let Some(line_start_boundary) = self.wrap_boundaries.get(wrapped_line_ix - 1) else {
                return Err(0);
            };
            let run = &self.unwrapped_layout.runs[line_start_boundary.run_ix];
            let glyph = &run.glyphs[line_start_boundary.glyph_ix];
            wrapped_line_start_index = glyph.index;
            wrapped_line_start_x = glyph.position.x;
        } else {
            wrapped_line_start_index = 0;
            wrapped_line_start_x = Pixels::ZERO;
        };

        let wrapped_line_end_index;
        let wrapped_line_end_x;
        if wrapped_line_ix < self.wrap_boundaries.len() {
            let next_wrap_boundary_ix = wrapped_line_ix;
            let next_wrap_boundary = self.wrap_boundaries[next_wrap_boundary_ix];
            let run = &self.unwrapped_layout.runs[next_wrap_boundary.run_ix];
            let glyph = &run.glyphs[next_wrap_boundary.glyph_ix];
            wrapped_line_end_index = glyph.index;
            wrapped_line_end_x = glyph.position.x;
        } else {
            wrapped_line_end_index = self.unwrapped_layout.len;
            wrapped_line_end_x = self.unwrapped_layout.width;
        };

        let mut position_in_unwrapped_line = position;
        position_in_unwrapped_line.x += wrapped_line_start_x;
        if position_in_unwrapped_line.x < wrapped_line_start_x {
            Err(wrapped_line_start_index)
        } else if position_in_unwrapped_line.x >= wrapped_line_end_x {
            Err(wrapped_line_end_index)
        } else {
            if closest {
                Ok(self
                    .unwrapped_layout
                    .closest_index_for_x(position_in_unwrapped_line.x))
            } else {
                // The shaper can place a trailing zero-width wrap boundary glyph slightly past
                // the line's width, so the row can extend past where `index_for_x` has glyphs.
                self.unwrapped_layout
                    .index_for_x(position_in_unwrapped_line.x)
                    .ok_or(wrapped_line_end_index)
            }
        }
    }

    /// Returns the pixel position for the given byte index.
    pub fn position_for_index(&self, index: usize, line_height: Pixels) -> Option<Point<Pixels>> {
        let mut line_start_ix = 0;
        let line_end_indices = self
            .wrap_boundaries
            .iter()
            .map(|wrap_boundary| {
                let run = &self.unwrapped_layout.runs[wrap_boundary.run_ix];
                let glyph = &run.glyphs[wrap_boundary.glyph_ix];
                glyph.index
            })
            .chain([self.len()])
            .enumerate();
        for (ix, line_end_ix) in line_end_indices {
            let line_y = ix as f32 * line_height;
            if index < line_start_ix {
                break;
            } else if index > line_end_ix {
                line_start_ix = line_end_ix;
                continue;
            } else {
                let line_start_x = self.unwrapped_layout.x_for_index(line_start_ix);
                let x = self.unwrapped_layout.x_for_index(index) - line_start_x;
                return Some(point(x, line_y));
            }
        }

        None
    }
}

/// Moves the layouts in `unused` that are held outside the cache into `cache`, and drops
/// the rest. The two never share a key, so only the smaller map's entries are moved.
fn keep_held_layouts<V: HeldLayout>(
    cache: &mut FxHashMap<Arc<CacheKey>, V>,
    unused: &mut FxHashMap<Arc<CacheKey>, V>,
) {
    unused.retain(|_, layout| layout.is_held());
    if unused.len() > cache.len() {
        std::mem::swap(cache, unused);
    }
    cache.extend(unused.drain());
}

trait HeldLayout {
    /// Whether something outside the cache holds this layout.
    fn is_held(&self) -> bool;
}

impl HeldLayout for Arc<WrappedLineLayout> {
    fn is_held(&self) -> bool {
        Arc::strong_count(self) > 1
    }
}

impl HeldLayout for CachedLine {
    fn is_held(&self) -> bool {
        Arc::strong_count(&self.layout) > 1
    }
}

/// An unwrapped line in the cache.
struct CachedLine {
    layout: Arc<LineLayout>,
    /// Whether the line has been wrapped.
    wrapped: bool,
    /// The line's [`LineLayout::wrap_break_indices`], once it has been wrapped twice. They
    /// are a function of the line's text and glyphs alone, which its cache key fixes, so
    /// they serve every width the line is wrapped at for as long as it stays cached.
    wrap_break_indices: Option<Box<[usize]>>,
    /// What a long line's wraps can go on from, once it has been wrapped.
    grown: Option<Box<GrownLine>>,
}

/// What the wraps of a long line can go on from.
struct GrownLine {
    /// The frame the line was first wrapped in, if its text wasn't among the recent texts
    /// then. Only the wraps made in that frame are kept, for the lines that grow from it in
    /// the next frames: a line wrapped again in a later frame, as when a pane is resized,
    /// keeps none, so that it can't take the place of a streamed paragraph's wrap.
    new_in_frame: Option<u32>,
    /// The text of a line wrapped recently that the line's text extends.
    grown_from: Option<GrownFrom>,
    /// The layout of that line, and whether the glyphs of both are the same up to
    /// `grown_from.same_breaks_up_to`. Weak, so that its address can't be another layout's.
    compared_with: Option<(Weak<LineLayout>, bool)>,
}

impl CachedLine {
    fn new(layout: Arc<LineLayout>) -> Self {
        Self {
            layout,
            wrapped: false,
            wrap_break_indices: None,
            grown: None,
        }
    }

    /// Wraps the line, whose text is `text`, at `wrap_width`. Most lines are wrapped at a
    /// single width, so a line's break opportunities are only stored with it, which costs
    /// an allocation, once it is wrapped again at another width.
    fn wrap(
        &mut self,
        text: &SharedString,
        wrap_width: Pixels,
        max_lines: Option<usize>,
        scratch: &mut WrapScratch,
    ) -> SmallVec<[WrapBoundary; 1]> {
        let WrapScratch {
            glyph_starts,
            break_indices,
            break_indices_line,
            glyphs,
            text_breaks,
            recent_wraps,
        } = scratch;
        #[cfg(test)]
        let grown = text.len() >= MIN_GROWN_LINE_LEN && !tests::GROWN_LINES_DISABLED.get();
        #[cfg(not(test))]
        let grown = text.len() >= MIN_GROWN_LINE_LEN;
        let in_scratch = std::ptr::eq(break_indices_line.as_ptr(), Arc::as_ptr(&self.layout));
        if !in_scratch && self.wrap_break_indices.is_none() {
            if grown && self.grown.is_none() {
                let (text_breaks, new_text) = text_breaks.find(text);
                self.grown = Some(Box::new(GrownLine {
                    new_in_frame: new_text.then_some(recent_wraps.frame),
                    grown_from: text_breaks.grown_from.clone(),
                    compared_with: None,
                }));
                self.layout.wrap_break_indices(
                    text,
                    text_breaks.breaks.iter().map(|&index| index as usize),
                    glyph_starts,
                    break_indices,
                );
            } else if let Some(text_breaks) = text_breaks.get(text).filter(|_| grown) {
                // A long line wrapped before is wrapped again at another width: it takes its
                // text's break opportunities if they are still kept, but doesn't make its
                // text a recent one, which could push out a streamed paragraph's.
                self.layout.wrap_break_indices(
                    text,
                    text_breaks.breaks.iter().map(|&index| index as usize),
                    glyph_starts,
                    break_indices,
                );
            } else {
                self.layout.wrap_break_indices(
                    text,
                    LineWrapper::break_indices(text),
                    glyph_starts,
                    break_indices,
                );
            }
            *break_indices_line = Arc::downgrade(&self.layout);
        }
        let break_indices = match &mut self.wrap_break_indices {
            Some(stored) => &**stored,
            None if self.wrapped => &**self
                .wrap_break_indices
                .insert(Box::from(break_indices.as_slice())),
            None => {
                self.wrapped = true;
                break_indices.as_slice()
            }
        };
        let Some(grown) = self.grown.as_deref_mut().filter(|_| grown) else {
            return self
                .layout
                .wrap_boundaries(text, wrap_width, max_lines, break_indices, glyphs);
        };

        // A long line that grew from one wrapped recently at the same width goes on from the
        // last rows of that one, as far as they are the same.
        let layout = &self.layout;
        let resume_from = grown.grown_from.as_ref().and_then(|grown_from| {
            let (wrap_ix, wrap) = recent_wraps.wraps.iter().enumerate().find(|(_, wrap)| {
                wrap.wrap_width.0.to_bits() == wrap_width.0.to_bits()
                    && wrap.max_lines == max_lines
                    && wrap.text == grown_from.text
            })?;
            let resume = wrap
                .resumes
                .iter()
                .rev()
                .find(|resume| resume.read_up_to <= grown_from.same_breaks_up_to)?;
            // The line's wraps at other widths grew from the same layout: its glyphs are
            // compared once.
            let same_glyphs = match &grown.compared_with {
                Some((compared, same_glyphs)) if compared.ptr_eq(&wrap.layout) => *same_glyphs,
                _ => {
                    let previous = wrap.layout.upgrade()?;
                    let same_glyphs =
                        layout.same_glyphs_up_to(&previous, grown_from.same_breaks_up_to);
                    grown.compared_with = Some((wrap.layout.clone(), same_glyphs));
                    same_glyphs
                }
            };
            same_glyphs.then_some((wrap_ix, resume))
        });
        #[cfg(test)]
        if resume_from.is_some() {
            tests::WRAP_RESUMES.set(tests::WRAP_RESUMES.get() + 1);
        }
        let mut resumes = SmallVec::new();
        let boundaries = self.layout.resume_wrap(
            text,
            wrap_width,
            max_lines,
            break_indices,
            glyphs,
            resume_from.map(|(wrap_ix, resume)| (&*recent_wraps.wraps[wrap_ix].boundaries, resume)),
            &mut resumes,
        );
        if grown.new_in_frame == Some(recent_wraps.frame) {
            let replaces = resume_from.map(|(wrap_ix, _)| wrap_ix);
            recent_wraps.insert(
                RecentWrap {
                    text: text.clone(),
                    layout: Arc::downgrade(&self.layout),
                    wrap_width,
                    max_lines,
                    boundaries: boundaries.clone(),
                    resumes,
                    age: 0,
                },
                replaces,
            );
        }
        boundaries
    }
}

pub(crate) struct LineLayoutCache {
    state: RefCell<LineLayoutCacheState>,
    wrap_scratch: RefCell<WrapScratch>,
    platform_text_system: Arc<dyn PlatformTextSystem>,
    /// Advances when [`TextSystem::add_fonts`] successfully changes the font database.
    font_generation: Arc<AtomicUsize>,
    /// Records the generation represented by both frame caches.
    cached_font_generation: AtomicUsize,
}

#[derive(Default)]
struct WrapScratch {
    /// One bit per byte offset of the text, set where a glyph starts.
    glyph_starts: Vec<u64>,
    /// The break opportunities computed last, for the line `break_indices_line` points to.
    break_indices: Vec<usize>,
    /// The line `break_indices` belong to. Weak, so that it doesn't keep the line cached;
    /// its allocation outlives it, so no other line can take its address meanwhile.
    break_indices_line: Weak<LineLayout>,
    /// The line's glyphs in paint order, keeping only the first of consecutive glyphs
    /// that share a source index.
    glyphs: Vec<WrapGlyph>,
    /// The line break opportunities in the texts of the long lines wrapped last.
    text_breaks: RecentTextBreaks,
    /// How the long lines wrapped last were wrapped.
    recent_wraps: RecentWraps,
}

/// How many wraps [`RecentWraps`] keeps.
const MAX_RECENT_WRAPS: usize = 4;

/// How the long lines wrapped last were wrapped, for the lines that grow from them to go on
/// from their last rows.
#[derive(Default)]
struct RecentWraps {
    wraps: SmallVec<[RecentWrap; MAX_RECENT_WRAPS]>,
    /// Counts frames, to tell which lines were first wrapped in this one.
    frame: u32,
}

struct RecentWrap {
    text: SharedString,
    /// Weak, so that it doesn't keep the line cached, which [`keep_held_layouts`] would.
    layout: Weak<LineLayout>,
    wrap_width: Pixels,
    max_lines: Option<usize>,
    boundaries: SmallVec<[WrapBoundary; 1]>,
    resumes: SmallVec<[WrapResume; 2]>,
    /// Frames since the wrap was made.
    age: u8,
}

impl RecentWraps {
    /// Keeps `wrap`, in place of the wrap at `replaces`, which it went on from.
    fn insert(&mut self, wrap: RecentWrap, replaces: Option<usize>) {
        let same = self.wraps.iter().position(|recent| {
            recent.wrap_width.0.to_bits() == wrap.wrap_width.0.to_bits()
                && recent.max_lines == wrap.max_lines
                && recent.text == wrap.text
        });
        if let Some(index) = same.or(replaces) {
            self.wraps[index] = wrap;
        } else if self.wraps.len() < MAX_RECENT_WRAPS {
            self.wraps.push(wrap);
        } else if let Some(oldest) =
            (0..self.wraps.len()).max_by_key(|&index| self.wraps[index].age)
        {
            self.wraps[oldest] = wrap;
        }
    }

    /// Forgets the wraps made before the last frames.
    fn finish_frame(&mut self) {
        self.wraps.retain(|wrap| {
            wrap.age += 1;
            wrap.age <= MAX_TEXT_BREAKS_AGE
        });
        self.frame = self.frame.wrapping_add(1);
    }
}

/// Lines at least this long find the line break opportunities in their text from those in a
/// text they extend, which was wrapped recently, rather than from the whole text: a streamed
/// paragraph grows at its end every frame.
const MIN_GROWN_LINE_LEN: usize = 256;

/// How many texts' line break opportunities [`RecentTextBreaks`] keeps.
const MAX_RECENT_TEXT_BREAKS: usize = 4;

/// How many frames [`RecentTextBreaks`] keeps the break opportunities of a text no line was
/// wrapped with.
const MAX_TEXT_BREAKS_AGE: u8 = 2;

/// The line break opportunities in the texts of the long lines wrapped last, every one
/// [`LineWrapper::break_indices`] finds, so that the opportunities in a text that extends one
/// of them are only looked for in what was added.
#[derive(Default)]
struct RecentTextBreaks {
    texts: SmallVec<[TextBreaks; MAX_RECENT_TEXT_BREAKS]>,
}

struct TextBreaks {
    text: SharedString,
    breaks: Vec<u32>,
    grown_from: Option<GrownFrom>,
    /// Frames since a line was wrapped with these.
    age: u8,
}

/// A text that a longer one starts with, and up to where both have the same line break
/// opportunities.
#[derive(Clone)]
struct GrownFrom {
    text: SharedString,
    /// An offset in the shorter text up to which, included, the opportunities are the same.
    same_breaks_up_to: usize,
}

impl RecentTextBreaks {
    /// The line break opportunities in `text`, as [`LineWrapper::break_indices`] finds them,
    /// and whether they weren't kept already.
    fn find(&mut self, text: &SharedString) -> (&TextBreaks, bool) {
        let (index, new_text) = match self.texts.iter().position(|recent| recent.text == *text) {
            Some(index) => (index, false),
            None => {
                let (breaks, grown_from) = match self.longest_prefix_of(text) {
                    Some(prefix) => {
                        let prefix = &self.texts[prefix];
                        let mut breaks = Vec::with_capacity(prefix.breaks.len() + 16);
                        let restart = restart_point(&prefix.text, &prefix.breaks);
                        breaks.extend_from_slice(&prefix.breaks[..restart.breaks_before]);
                        breaks.extend(
                            LineWrapper::break_indices(&text[restart.index..])
                                .map(|index| (restart.index + index) as u32),
                        );
                        let grown_from = (restart.index > 0).then(|| GrownFrom {
                            text: prefix.text.clone(),
                            same_breaks_up_to: restart.index,
                        });
                        (breaks, grown_from)
                    }
                    None => (
                        LineWrapper::break_indices(text)
                            .map(|index| index as u32)
                            .collect(),
                        None,
                    ),
                };
                let text_breaks = TextBreaks {
                    text: text.clone(),
                    breaks,
                    grown_from,
                    age: 0,
                };
                if self.texts.len() < MAX_RECENT_TEXT_BREAKS {
                    self.texts.push(text_breaks);
                    (self.texts.len() - 1, true)
                } else {
                    // The text that went longest without being wrapped makes room.
                    let oldest = (0..self.texts.len())
                        .max_by_key(|&index| self.texts[index].age)
                        .unwrap_or(0);
                    self.texts[oldest] = text_breaks;
                    (oldest, true)
                }
            }
        };
        let text_breaks = &mut self.texts[index];
        text_breaks.age = 0;
        (text_breaks, new_text)
    }

    /// The kept line break opportunities in `text`, if any, without making it a recent text.
    fn get(&self, text: &str) -> Option<&TextBreaks> {
        self.texts.iter().find(|recent| recent.text == text)
    }

    /// The longest of the texts that `text` extends.
    fn longest_prefix_of(&self, text: &str) -> Option<usize> {
        // Texts longer than a `u32` can index aren't kept.
        if u32::try_from(text.len()).is_err() {
            return None;
        }
        (0..self.texts.len())
            .filter(|&index| {
                let prefix = &self.texts[index].text;
                prefix.len() < text.len() && text.as_bytes().starts_with(prefix.as_bytes())
            })
            .max_by_key(|&index| self.texts[index].text.len())
    }

    /// Forgets the texts that no line was wrapped with in the last frames.
    fn finish_frame(&mut self) {
        self.texts.retain(|text_breaks| {
            text_breaks.age += 1;
            text_breaks.age <= MAX_TEXT_BREAKS_AGE
        });
    }
}

/// Where the line breaker can be run again on a text that extends `text`, whose line break
/// opportunities are `breaks`, to find the same opportunities in the rest of the longer text
/// as running it on the whole of it.
struct RestartPoint {
    /// A byte offset in `text`, and an opportunity in either text.
    index: usize,
    /// How many of `breaks` come before `index`, the same in either text.
    breaks_before: usize,
}

/// The last line break opportunity in `text` that has a space (U+0020) before it and an ASCII
/// letter or digit after it, or the start of the text.
///
/// The Unicode line breaking rules (UAX #14) give an opportunity between a space (class SP)
/// and a letter or digit (AL or NU) the same meaning as the start of a text:
/// - Whether there are opportunities up to such an opportunity `b` doesn't depend on what
///   comes after the character at `b`, so what is appended can't change them. Rules look
///   ahead of an opportunity through spaces (LB7), combining marks (LB9), and numbers
///   (LB25), never past a letter or digit that follows a space, and the decision at `b`
///   itself only reads that letter or digit (LB18, LB23, LB24, LB30).
/// - Every rule that looks back from a later opportunity through a space lists the start of
///   the text with the space (LB8, LB14, LB15a, LB20a), or stops at the character the space
///   is before (LB14-LB17 only decide that opportunity). The others look back through
///   characters that can't be a space followed by a letter or digit: combining marks (LB9),
///   numbers (LB25), regional indicators (LB30a), aksaras (LB28a), Hebrew letters (LB21a).
///
/// So the opportunities after `b` are those the line breaker finds in the text from `b` on.
/// `test_text_breaks_restart_like_a_whole_text` checks it on random texts.
fn restart_point(text: &str, breaks: &[u32]) -> RestartPoint {
    let bytes = text.as_bytes();
    for (breaks_before, &index) in breaks.iter().enumerate().rev() {
        let index = index as usize;
        if index > 0
            && index < bytes.len()
            && bytes[index - 1] == b' '
            && bytes[index].is_ascii_alphanumeric()
        {
            return RestartPoint {
                index,
                breaks_before,
            };
        }
    }
    RestartPoint {
        index: 0,
        breaks_before: 0,
    }
}

#[derive(Clone, Copy)]
struct WrapGlyph {
    boundary: WrapBoundary,
    index: usize,
    x: Pixels,
}

#[derive(Default)]
struct LineLayoutCacheState {
    previous_frame: FrameCache,
    current_frame: FrameCache,
}

#[derive(Default)]
struct FrameCache {
    lines: FxHashMap<Arc<CacheKey>, CachedLine>,
    wrapped_lines: FxHashMap<Arc<CacheKey>, Arc<WrappedLineLayout>>,
    used_lines: Vec<Arc<CacheKey>>,
    used_wrapped_lines: Vec<Arc<CacheKey>>,
}

#[derive(Clone, Default)]
pub(crate) struct LineLayoutIndex {
    font_generation: usize,
    lines_index: usize,
    wrapped_lines_index: usize,
}

impl LineLayoutIndex {
    /// Where this index, recorded inside `old`, is once `old` has been replayed by
    /// `reuse_layouts` starting at `new_start`, or `None` if it isn't inside `old`.
    ///
    /// A range replayed across a font change isn't copied, and neither will an index
    /// recorded inside it be, so such an index is kept as it is.
    pub(crate) fn rebased(&self, old: &std::ops::Range<Self>, new_start: &Self) -> Option<Self> {
        if self.font_generation != old.start.font_generation
            || old.start.font_generation != new_start.font_generation
        {
            return Some(self.clone());
        }
        let rebase = |index: usize, start: usize, end: usize, new_start: usize| {
            (start..=end)
                .contains(&index)
                .then(|| index - start + new_start)
        };
        Some(Self {
            font_generation: self.font_generation,
            lines_index: rebase(
                self.lines_index,
                old.start.lines_index,
                old.end.lines_index,
                new_start.lines_index,
            )?,
            wrapped_lines_index: rebase(
                self.wrapped_lines_index,
                old.start.wrapped_lines_index,
                old.end.wrapped_lines_index,
                new_start.wrapped_lines_index,
            )?,
        })
    }
}

impl LineLayoutCache {
    pub fn new(
        platform_text_system: Arc<dyn PlatformTextSystem>,
        font_generation: Arc<AtomicUsize>,
    ) -> Self {
        let cached_font_generation = font_generation.load(Ordering::Acquire);
        Self {
            state: RefCell::default(),
            wrap_scratch: RefCell::default(),
            platform_text_system,
            font_generation,
            cached_font_generation: AtomicUsize::new(cached_font_generation),
        }
    }

    pub fn layout_index(&self) -> LineLayoutIndex {
        let font_generation = self.clear_if_font_generation_changed();
        let state = self.state.borrow();
        let frame = &state.current_frame;
        LineLayoutIndex {
            font_generation,
            lines_index: frame.used_lines.len(),
            wrapped_lines_index: frame.used_wrapped_lines.len(),
        }
    }

    pub fn reuse_layouts(&self, range: Range<LineLayoutIndex>) {
        let font_generation = self.clear_if_font_generation_changed();
        if range.start.font_generation != font_generation
            || range.end.font_generation != font_generation
        {
            return;
        }
        let mut state = self.state.borrow_mut();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
        } = &mut *state;

        for key in &previous_frame.used_lines[range.start.lines_index..range.end.lines_index] {
            if let Some((key, line)) = previous_frame.lines.remove_entry(key) {
                current_frame.lines.insert(key, line);
            }
            current_frame.used_lines.push(key.clone());
        }

        for key in &previous_frame.used_wrapped_lines
            [range.start.wrapped_lines_index..range.end.wrapped_lines_index]
        {
            if let Some((key, line)) = previous_frame.wrapped_lines.remove_entry(key) {
                current_frame.wrapped_lines.insert(key, line);
            }
            current_frame.used_wrapped_lines.push(key.clone());
        }
    }

    pub fn truncate_layouts(&self, index: LineLayoutIndex) {
        let font_generation = self.clear_if_font_generation_changed();
        if index.font_generation != font_generation {
            return;
        }
        let mut state = self.state.borrow_mut();
        let current_frame = &mut state.current_frame;
        current_frame.used_lines.truncate(index.lines_index);
        current_frame
            .used_wrapped_lines
            .truncate(index.wrapped_lines_index);
    }

    pub fn finish_frame(&self) {
        let _font_generation = self.clear_if_font_generation_changed();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
        } = &mut *self.state.borrow_mut();
        std::mem::swap(previous_frame, current_frame);
        // Text that kept its measurement isn't shaped again, so the layouts it holds must
        // stay cached. Wrapped lines go first, since they hold their unwrapped lines.
        keep_held_layouts(
            &mut previous_frame.wrapped_lines,
            &mut current_frame.wrapped_lines,
        );
        keep_held_layouts(&mut previous_frame.lines, &mut current_frame.lines);
        current_frame.used_lines.clear();
        let mut wrap_scratch = self.wrap_scratch.borrow_mut();
        wrap_scratch.text_breaks.finish_frame();
        wrap_scratch.recent_wraps.finish_frame();
        current_frame.used_wrapped_lines.clear();
    }

    #[cfg(test)]
    pub(crate) fn last_frame_wrapped_line_count(&self) -> usize {
        self.state.borrow().previous_frame.used_wrapped_lines.len()
    }

    pub fn layout_wrapped_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        wrap_width: Option<Pixels>,
        max_lines: Option<usize>,
    ) -> Arc<WrappedLineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let _font_generation = self.clear_if_font_generation_changed();
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width,
            max_lines,
            force_width: None,
        } as &dyn AsCacheKeyRef;

        let state = self.state.borrow();
        if let Some(layout) = state.current_frame.wrapped_lines.get(key) {
            return layout.clone();
        }
        drop(state);

        let mut state = self.state.borrow_mut();
        let previous_frame_entry = state.previous_frame.wrapped_lines.remove_entry(key);
        if let Some((key, layout)) = previous_frame_entry {
            state
                .current_frame
                .wrapped_lines
                .insert(key.clone(), layout.clone());
            state.current_frame.used_wrapped_lines.push(key);
            layout
        } else {
            drop(state);
            let text = SharedString::from(text);
            let (unwrapped_layout, wrap_boundaries) =
                self.with_line::<&SharedString, _>(&text, font_size, runs, None, |line| {
                    let wrap_boundaries = match wrap_width {
                        Some(wrap_width) => line.wrap(
                            &text,
                            wrap_width,
                            max_lines,
                            &mut self.wrap_scratch.borrow_mut(),
                        ),
                        None => SmallVec::new(),
                    };
                    (line.layout.clone(), wrap_boundaries)
                });
            let layout = Arc::new(WrappedLineLayout {
                unwrapped_layout,
                wrap_boundaries,
                wrap_width,
            });
            let key = Arc::new(CacheKey {
                text,
                font_size,
                runs: SmallVec::from(runs),
                wrap_width,
                max_lines,
                force_width: None,
            });

            let mut state = self.state.borrow_mut();
            state
                .current_frame
                .wrapped_lines
                .insert(key.clone(), layout.clone());
            state.current_frame.used_wrapped_lines.push(key);

            layout
        }
    }

    pub fn layout_line<Text>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        force_width: Option<Pixels>,
    ) -> Arc<LineLayout>
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        self.with_line(text, font_size, runs, force_width, |line| {
            line.layout.clone()
        })
    }

    /// Calls `f` with the cached unwrapped line, laying it out if it isn't cached.
    fn with_line<Text, R>(
        &self,
        text: Text,
        font_size: Pixels,
        runs: &[FontRun],
        force_width: Option<Pixels>,
        f: impl FnOnce(&mut CachedLine) -> R,
    ) -> R
    where
        Text: AsRef<str>,
        SharedString: From<Text>,
    {
        let _font_generation = self.clear_if_font_generation_changed();
        let key = &CacheKeyRef {
            text: text.as_ref(),
            font_size,
            runs,
            wrap_width: None,
            max_lines: None,
            force_width,
        } as &dyn AsCacheKeyRef;

        let mut state = self.state.borrow_mut();
        let LineLayoutCacheState {
            previous_frame,
            current_frame,
        } = &mut *state;
        if let Some(line) = current_frame.lines.get_mut(key) {
            return f(line);
        }

        let (key, line) = if let Some(entry) = previous_frame.lines.remove_entry(key) {
            entry
        } else {
            let text = SharedString::from(text);
            let mut layout = self
                .platform_text_system
                .layout_line(&text, font_size, runs);

            if let Some(force_width) = force_width {
                apply_force_width_to_layout(&mut layout, force_width);
            }

            let key = Arc::new(CacheKey {
                text,
                font_size,
                runs: SmallVec::from(runs),
                wrap_width: None,
                max_lines: None,
                force_width,
            });
            (key, CachedLine::new(Arc::new(layout)))
        };
        current_frame.used_lines.push(key.clone());
        f(current_frame.lines.entry(key).or_insert(line))
    }

    fn clear_if_font_generation_changed(&self) -> usize {
        let font_generation = self.font_generation.load(Ordering::Acquire);
        if self.cached_font_generation.load(Ordering::Acquire) == font_generation {
            return font_generation;
        }

        let mut state = self.state.borrow_mut();
        if self.cached_font_generation.load(Ordering::Acquire) == font_generation {
            return font_generation;
        }

        *state = LineLayoutCacheState::default();
        self.cached_font_generation
            .store(font_generation, Ordering::Release);
        font_generation
    }
}

// Combining marks (e.g. Thai vowel signs, Arabic diacritics) are shaped by
// HarfBuzz at the same x position as their base character. The force-width
// loop must not advance the cell counter for these zero-advance glyphs,
// otherwise they get displaced into the next cell. We detect them by checking
// whether shaped x has advanced by at least half a cell beyond the last base.
fn apply_force_width_to_layout(layout: &mut LineLayout, force_width: Pixels) {
    let mut glyph_pos: usize = 0;
    // NEG_INFINITY ensures the first glyph is always classified as a base.
    let mut last_base_shaped_x = px(f32::NEG_INFINITY);
    let mut last_base_actual_x = px(0.);

    for run in layout.runs.iter_mut() {
        for position in run.glyphs.positions_mut() {
            let shaped_x = position.x;

            if shaped_x > last_base_shaped_x + force_width * 0.5 {
                let forced_x = glyph_pos * force_width;
                if (shaped_x - forced_x).abs() > px(1.) {
                    position.x = forced_x;
                }
                last_base_shaped_x = shaped_x;
                last_base_actual_x = position.x;
                glyph_pos += 1;
            } else {
                position.x = last_base_actual_x + (shaped_x - last_base_shaped_x);
            }
        }
    }
}

/// A run of text with a single font.
#[derive(Copy, Clone, Debug, Eq, PartialEq, Hash)]
#[expect(missing_docs)]
pub struct FontRun {
    pub len: usize,
    pub font_id: FontId,
}

trait AsCacheKeyRef {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_>;
}

#[derive(Clone, Debug, Eq)]
struct CacheKey {
    text: SharedString,
    font_size: Pixels,
    runs: SmallVec<[FontRun; 1]>,
    wrap_width: Option<Pixels>,
    max_lines: Option<usize>,
    force_width: Option<Pixels>,
}

#[derive(Copy, Clone, PartialEq, Eq, Hash)]
struct CacheKeyRef<'a> {
    text: &'a str,
    font_size: Pixels,
    runs: &'a [FontRun],
    wrap_width: Option<Pixels>,
    max_lines: Option<usize>,
    force_width: Option<Pixels>,
}

impl PartialEq for dyn AsCacheKeyRef + '_ {
    fn eq(&self, other: &dyn AsCacheKeyRef) -> bool {
        self.as_cache_key_ref() == other.as_cache_key_ref()
    }
}

impl Eq for dyn AsCacheKeyRef + '_ {}

impl Hash for dyn AsCacheKeyRef + '_ {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state)
    }
}

impl AsCacheKeyRef for CacheKey {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        CacheKeyRef {
            text: &self.text,
            font_size: self.font_size,
            runs: self.runs.as_slice(),
            wrap_width: self.wrap_width,
            max_lines: self.max_lines,
            force_width: self.force_width,
        }
    }
}

impl PartialEq for CacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.as_cache_key_ref().eq(&other.as_cache_key_ref())
    }
}

impl Hash for CacheKey {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_cache_key_ref().hash(state);
    }
}

impl<'a> Borrow<dyn AsCacheKeyRef + 'a> for Arc<CacheKey> {
    fn borrow(&self) -> &(dyn AsCacheKeyRef + 'a) {
        self.as_ref() as &dyn AsCacheKeyRef
    }
}

impl AsCacheKeyRef for CacheKeyRef<'_> {
    fn as_cache_key_ref(&self) -> CacheKeyRef<'_> {
        *self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GlyphId, NoopTextSystem, TextRun, TextSystem, WindowTextSystem, font};
    use std::cell::Cell;

    thread_local! {
        /// Makes long lines find their break opportunities and wraps from the start, to
        /// compare against.
        pub(super) static GROWN_LINES_DISABLED: Cell<bool> = const { Cell::new(false) };
        /// How many wraps went on from the wrap of a line they grew from.
        pub(super) static WRAP_RESUMES: Cell<usize> = const { Cell::new(0) };
    }

    #[test]
    fn shape_line_shares_its_text_with_the_layout_cache() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        // Long enough to be stored on the heap rather than inline.
        let text = SharedString::from("let value = compute_something(argument_one, argument_two);");
        let runs = [TextRun {
            len: text.len(),
            font: font(".ZedMono"),
            ..Default::default()
        }];

        text_system.shape_line(text.clone(), px(14.), &runs, None);
        let state = text_system.line_layout_cache.state.borrow();
        let (key, _) = state.current_frame.lines.iter().next().unwrap();
        assert_eq!(key.text.as_ptr(), text.as_ptr());
    }

    #[test]
    fn layouts_held_outside_the_cache_outlive_frames_that_dont_use_them() {
        let text_system =
            WindowTextSystem::new(Arc::new(TextSystem::new(Arc::new(NoopTextSystem::new()))));
        let shape = |text: &'static str| {
            let runs = [TextRun {
                len: text.len(),
                font: font(".ZedMono"),
                ..Default::default()
            }];
            text_system
                .shape_text(text.into(), px(14.), &runs, Some(px(100.)), None)
                .unwrap()
                .remove(0)
                .layout
        };

        let held = shape("held");
        let dropped = Arc::downgrade(&shape("dropped").unwrapped_layout);
        for _ in 0..3 {
            text_system.finish_frame();
        }

        assert!(Arc::ptr_eq(&shape("held"), &held));
        assert!(dropped.upgrade().is_none());
    }

    fn glyph_at(x: f32, index: usize) -> ShapedGlyph {
        ShapedGlyph {
            id: GlyphId(0),
            position: point(px(x), px(0.)),
            index,
            is_emoji: false,
        }
    }

    #[test]
    fn split_preserves_glyph_order_across_run_joins() {
        for indices in [
            [1, 1, 1, 1],
            [0, 0, 2, 3],
            [3, 1, 1, 0],
            [1, 3, 0, 2],
            [0, 2, 1, 0],
        ] {
            let source: Vec<_> = indices
                .iter()
                .enumerate()
                .map(|(x, &index)| glyph_at(x as f32, index))
                .collect();
            for join in 0..=source.len() {
                let mut glyphs = ShapedGlyphs::from_vec(source[..join].to_vec());
                let mut suffix = source[join..].iter().cloned().collect();
                glyphs.append(&mut suffix);
                assert_eq!(glyphs.order, ShapedGlyphs::from_vec(source.clone()).order);
                assert_eq!(suffix.order, GlyphIndexOrder::Constant);
                for split in 0..=4 {
                    let (left, right) = glyphs.split_at_index(split, px(10.));
                    for (half, is_right) in [(left, false), (right, true)] {
                        assert_eq!(half.order, ShapedGlyphs::from_vec(half.to_vec()).order);
                        let actual = half.iter().map(|g| (g.index, g.position.x));
                        let expected = source
                            .iter()
                            .filter(|g| (g.index >= split) == is_right)
                            .map(|g| {
                                if is_right {
                                    (g.index - split, g.position.x - px(10.))
                                } else {
                                    (g.index, g.position.x)
                                }
                            });
                        assert!(
                            actual.eq(expected),
                            "indices={indices:?}, join={join}, split={split}"
                        );
                    }
                }
            }
        }
    }

    fn make_layout(glyphs: Vec<ShapedGlyph>) -> LineLayout {
        LineLayout {
            font_size: px(16.),
            width: px(100.),
            ascent: px(12.),
            descent: px(4.),
            runs: vec![ShapedRun {
                font_id: FontId(0),
                glyphs: ShapedGlyphs::from_vec(glyphs),
            }],
            len: 0,
        }
    }

    fn glyph_x_positions(layout: &LineLayout) -> Vec<f32> {
        layout.runs[0]
            .glyphs
            .iter()
            .map(|g| f32::from(g.position.x))
            .collect()
    }

    #[test]
    fn test_wrap_preserves_shaped_clusters() {
        let mut layout = make_layout(vec![
            glyph_at(0., 0),
            glyph_at(5., 0),
            glyph_at(10., 3),
            glyph_at(15., 3),
        ]);
        layout.width = px(20.);
        layout.len = "你好".len();
        assert_eq!(
            layout
                .compute_wrap_boundaries("你好", px(15.), None, &mut WrapScratch::default())
                .as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 2
            }],
        );

        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(10., 0)]);
        layout.width = px(20.);
        layout.len = 1;
        assert!(
            layout
                .compute_wrap_boundaries("a", px(10.), None, &mut WrapScratch::default())
                .is_empty()
        );
    }

    #[test]
    fn test_wrap_right_to_left_text() {
        for (text, indices, expected_boundaries) in [
            ("אבג דהו", vec![11, 9, 7, 6, 4, 2, 0], vec![4]),
            ("a אבג b", vec![0, 1, 6, 4, 2, 8, 9], vec![2, 6]),
        ] {
            let mut layout = make_layout(
                indices
                    .iter()
                    .enumerate()
                    .map(|(position, index)| glyph_at(position as f32 * 10., *index))
                    .collect(),
            );
            layout.width = px(indices.len() as f32 * 10.);
            layout.len = text.len();
            assert_eq!(
                layout.compute_wrap_boundaries(text, px(40.), None, &mut WrapScratch::default()),
                expected_boundaries
                    .into_iter()
                    .map(|glyph_ix| WrapBoundary {
                        run_ix: 0,
                        glyph_ix
                    })
                    .collect::<SmallVec<[WrapBoundary; 1]>>(),
                "{text:?}",
            );
        }
    }

    #[test]
    fn test_wrap_ignores_breaks_inside_shaped_clusters() {
        let text = "x a-bcde";
        let mut layout = make_layout(
            [0, 1, 2, 5, 6, 7]
                .into_iter()
                .map(|index| glyph_at(index as f32 * 10., index))
                .collect(),
        );
        layout.width = px(80.);
        layout.len = text.len();
        assert_eq!(
            layout
                .compute_wrap_boundaries(text, px(60.), None, &mut WrapScratch::default())
                .as_slice(),
            &[WrapBoundary {
                run_ix: 0,
                glyph_ix: 2
            }],
        );
    }

    /// `LayoutLine::compute_wrap_boundaries` as it was before it was optimized: the
    /// reference the current implementation must agree with on every input.
    fn reference_wrap_boundaries(
        layout: &LineLayout,
        text: &str,
        wrap_width: Pixels,
        max_lines: Option<usize>,
    ) -> SmallVec<[WrapBoundary; 1]> {
        use gpui_util::collections::FxHashSet;
        use itertools::Itertools as _;

        let mut boundaries = SmallVec::new();
        let mut current_segment: Option<Range<usize>> = None;
        let mut last_candidate_ix = None;
        let mut last_candidate_x = px(0.);
        let mut last_boundary = WrapBoundary {
            run_ix: 0,
            glyph_ix: 0,
        };
        let mut last_boundary_x = px(0.);
        let glyph_indices: FxHashSet<usize> = layout
            .runs
            .iter()
            .flat_map(|run| run.glyphs.iter().map(|glyph| glyph.index))
            .collect();
        let break_indices: Vec<usize> = LineWrapper::break_indices(text)
            .filter(|index| glyph_indices.contains(index))
            .collect();
        let mut glyphs = layout
            .runs
            .iter()
            .enumerate()
            .flat_map(move |(run_ix, run)| {
                run.glyphs.iter().enumerate().map(move |(glyph_ix, glyph)| {
                    (
                        WrapBoundary { run_ix, glyph_ix },
                        glyph.index,
                        glyph.position.x,
                    )
                })
            })
            .dedup_by(|(_, previous_index, ..), (_, index, ..)| previous_index == index)
            .peekable();

        while let Some((boundary, index, x)) = glyphs.next() {
            let byte = text.as_bytes()[index];
            if byte == b'\n' {
                continue;
            }

            if byte != b' '
                && current_segment
                    .as_ref()
                    .is_none_or(|segment| !segment.contains(&index))
            {
                let segment = break_indices.partition_point(|break_index| *break_index <= index);
                if current_segment.is_some() {
                    last_candidate_ix = Some(boundary);
                    last_candidate_x = x;
                }
                let start = segment
                    .checked_sub(1)
                    .and_then(|previous| break_indices.get(previous))
                    .copied()
                    .unwrap_or(0);
                let end = break_indices.get(segment).copied().unwrap_or(text.len());
                current_segment = Some(start..end);
            }

            let next_x = glyphs.peek().map_or(layout.width, |(_, _, x)| *x);
            let width = next_x - last_boundary_x;

            if width > wrap_width && boundary > last_boundary {
                if let Some(max_lines) = max_lines
                    && boundaries.len() >= max_lines.saturating_sub(1)
                {
                    break;
                }

                if let Some(last_candidate_ix) = last_candidate_ix.take() {
                    last_boundary = last_candidate_ix;
                    last_boundary_x = last_candidate_x;
                } else {
                    last_boundary = boundary;
                    last_boundary_x = x;
                }
                boundaries.push(last_boundary);
            }
        }

        boundaries
    }

    /// Builds a shaped-looking layout of `text`: glyphs that skip characters (ligatures),
    /// clusters of several glyphs per character, zero advances, right-to-left stretches
    /// painted in reverse source order, and runs split anywhere.
    fn random_layout(text: &str, rng: &mut impl rand::Rng) -> LineLayout {
        let mut indices = Vec::new();
        for (index, _) in text.char_indices() {
            match rng.random_range(0..10) {
                0 if index > 0 => {}
                1 => indices.extend([index, index]),
                _ => indices.push(index),
            }
        }
        if rng.random_bool(0.3) && indices.len() > 1 {
            let start = rng.random_range(0..indices.len());
            let end = rng.random_range(start..=indices.len());
            indices[start..end].reverse();
        }
        let mut x = px(0.);
        let mut runs = Vec::new();
        let mut glyphs = ShapedGlyphs::default();
        for index in indices {
            if !glyphs.is_empty() && rng.random_bool(0.1) {
                runs.push(ShapedRun {
                    font_id: FontId(runs.len()),
                    glyphs: std::mem::take(&mut glyphs),
                });
            }
            glyphs.push(glyph_at(x.into(), index));
            x += px(rng.random_range(0..=12) as f32 * 0.75);
        }
        runs.push(ShapedRun {
            font_id: FontId(runs.len()),
            glyphs,
        });
        LineLayout {
            font_size: px(16.),
            width: x,
            ascent: px(12.),
            descent: px(4.),
            runs,
            len: text.len(),
        }
    }

    #[test]
    fn test_wrap_boundaries_match_the_reference_implementation() {
        use rand::{Rng as _, SeedableRng as _, rngs::StdRng};

        const PIECES: &[&str] = &[
            "a",
            "b",
            "word",
            "Type",
            "fi",
            "ffl",
            "1",
            "2.5",
            " ",
            " ",
            " ",
            "  ",
            "-",
            ",",
            ".",
            "(",
            ")",
            "\"",
            "/",
            "\t",
            "\n",
            "é",
            "e\u{301}",
            "你",
            "好",
            "。",
            "אבג",
            " דהו",
            "مرحبا",
            "🙂",
            "👨‍👩‍👧",
            "🇫🇷",
            "\u{200b}",
            "\u{a0}",
        ];
        let mut rng = StdRng::seed_from_u64(0x5eed);
        let mut scratch = WrapScratch::default();
        for _ in 0..600 {
            let mut text = String::new();
            for _ in 0..rng.random_range(0..80) {
                text.push_str(PIECES[rng.random_range(0..PIECES.len())]);
            }
            if text.is_empty() {
                continue;
            }
            let layout = random_layout(&text, &mut rng);
            for wrap_width in [
                0.,
                1.,
                7.5,
                20.,
                45.,
                100.,
                1000.,
                rng.random_range(0. ..300.),
            ] {
                for max_lines in [None, Some(0), Some(1), Some(2), Some(5)] {
                    let wrap_width = px(wrap_width);
                    assert_eq!(
                        layout.compute_wrap_boundaries(&text, wrap_width, max_lines, &mut scratch),
                        reference_wrap_boundaries(&layout, &text, wrap_width, max_lines),
                        "{text:?} at {wrap_width:?}, max_lines {max_lines:?}",
                    );
                }
            }
        }
    }

    /// Pieces of text that the line breaking rules treat differently, for random texts.
    const LINE_BREAK_PIECES: &[&str] = &[
        "a",
        "b",
        "word",
        "Type",
        "x1",
        "1",
        "2.5",
        "1,000",
        "42%",
        "$",
        "€",
        "+",
        "#",
        " ",
        " ",
        " ",
        "  ",
        "-",
        "\u{2010}",
        "\u{2014}",
        ",",
        ".",
        ":",
        ";",
        "!",
        "?",
        "…",
        "(",
        ")",
        "[",
        "]",
        "{",
        "}",
        "\"",
        "'",
        "«",
        "»",
        "\u{201c}",
        "\u{201d}",
        "/",
        "\\",
        "\t",
        "\n",
        "\r\n",
        "é",
        "e\u{301}",
        "\u{301}",
        "\u{200b}",
        "\u{200d}",
        "\u{2060}",
        "\u{a0}",
        "\u{3000}",
        "你",
        "好",
        "。",
        "、",
        "「",
        "」",
        "한국어",
        "ภาษาไทย",
        "नमस्ते",
        "אבג",
        "א-ב",
        " דהו",
        "مرحبا",
        "🙂",
        "👍🏽",
        "👨‍👩‍👧",
        "🇫🇷",
        "🇩🇪",
        "\u{1f1e6}",
    ];

    fn random_line_break_text(rng: &mut impl rand::Rng, pieces: usize) -> String {
        let mut text = String::new();
        for _ in 0..pieces {
            text.push_str(LINE_BREAK_PIECES[rng.random_range(0..LINE_BREAK_PIECES.len())]);
        }
        text
    }

    #[test]
    fn test_text_breaks_restart_like_a_whole_text() {
        use rand::{Rng as _, SeedableRng as _, rngs::StdRng};

        let whole = |text: &str| -> Vec<u32> {
            LineWrapper::break_indices(text)
                .map(|index| index as u32)
                .collect()
        };
        let mut rng = StdRng::seed_from_u64(0x11b5);
        let mut restarted = 0;
        for _ in 0..3000 {
            // Prose that grows a piece at a time, and texts cut anywhere.
            let mut recent = RecentTextBreaks::default();
            let mut text = String::new();
            for _ in 0..rng.random_range(1..12) {
                let pieces = rng.random_range(1..4);
                let piece = random_line_break_text(&mut rng, pieces);
                if rng.random_bool(0.5) {
                    text.push(' ');
                }
                text.push_str(&piece);
                let shared = SharedString::from(text.clone());
                let restart = recent
                    .longest_prefix_of(&text)
                    .map(|prefix| {
                        let prefix = &recent.texts[prefix];
                        restart_point(&prefix.text, &prefix.breaks).index
                    })
                    .unwrap_or(0);
                if restart > 0 {
                    restarted += 1;
                }
                assert_eq!(
                    recent.find(&shared).0.breaks,
                    whole(&text),
                    "{text:?} from {restart}"
                );
            }

            let pieces = rng.random_range(0..40);
            let text = random_line_break_text(&mut rng, pieces);
            let cuts = text
                .char_indices()
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            if cuts.is_empty() {
                continue;
            }
            let cut = cuts[rng.random_range(0..cuts.len())];
            let mut recent = RecentTextBreaks::default();
            recent.find(&SharedString::from(text[..cut].to_string()));
            assert_eq!(
                recent.find(&SharedString::from(text.clone())).0.breaks,
                whole(&text),
                "{text:?} cut at {cut}"
            );
        }
        assert!(restarted > 1000, "restarted {restarted} times");
    }

    /// A layout of `text` as a shaper that doesn't look past a character would make it: what
    /// glyphs a character has, how far they advance and where runs split depend only on the
    /// character's offset and `seed`, so the layout of a text starts with the layout of any
    /// text it starts with. Characters can have no glyph (ligatures), two glyphs (clusters),
    /// or no advance.
    fn prefix_stable_layout(text: &str, seed: u64) -> LineLayout {
        let hash = |index: usize| {
            let mut hash = (index as u64 ^ seed).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            hash ^= hash >> 29;
            hash.wrapping_mul(0xbf58_476d_1ce4_e5b9) >> 7
        };
        let mut x = px(0.);
        let mut runs = Vec::new();
        let mut glyphs = ShapedGlyphs::default();
        for (index, _) in text.char_indices() {
            let hash = hash(index);
            if !glyphs.is_empty() && hash % 17 == 3 {
                runs.push(ShapedRun {
                    font_id: FontId(runs.len()),
                    glyphs: std::mem::take(&mut glyphs),
                });
            }
            match hash % 13 {
                0 if index > 0 => {}
                1 => {
                    glyphs.push(glyph_at(x.into(), index));
                    glyphs.push(glyph_at(f32::from(x) + 1.5, index));
                }
                _ => glyphs.push(glyph_at(x.into(), index)),
            }
            x += px(((hash >> 8) % 13) as f32 * 0.75);
        }
        runs.push(ShapedRun {
            font_id: FontId(runs.len()),
            glyphs,
        });
        LineLayout {
            font_size: px(16.),
            width: x,
            ascent: px(12.),
            descent: px(4.),
            runs,
            len: text.len(),
        }
    }

    #[test]
    fn test_growing_lines_wrap_like_cold_lines() {
        use rand::{Rng as _, SeedableRng as _, rngs::StdRng};

        let mut rng = StdRng::seed_from_u64(0x9e0);
        WRAP_RESUMES.set(0);
        let mut wraps = 0;
        for _ in 0..40 {
            let seed = rng.random();
            let mut text = String::new();
            while text.len() < MIN_GROWN_LINE_LEN {
                text.push_str(["lorem", "ipsum", "dolor", "sit", "amet,"][rng.random_range(0..5)]);
                text.push(' ');
            }
            // Wrapped at a width or two each frame, as text is measured, sometimes clamped.
            let max_lines = [None, None, Some(1), Some(3), Some(30)][rng.random_range(0..5)];
            let mut widths = vec![[0., 7.5, 45., 100., 333.3][rng.random_range(0..5)]];
            if rng.random_bool(0.5) {
                widths.push(rng.random_range(10. ..400.));
            }
            let mut scratch = WrapScratch::default();
            let mut previous_line = None;
            for _ in 0..40 {
                // Words, and sometimes what the line breaking rules treat differently.
                if rng.random_bool(0.7) {
                    text.push(' ');
                }
                if rng.random_bool(0.8) {
                    text.push_str(["word", "streamed", "a", "1.5", "x,"][rng.random_range(0..5)]);
                } else {
                    let pieces = rng.random_range(1..4);
                    text.push_str(&random_line_break_text(&mut rng, pieces));
                }
                let mut layout = prefix_stable_layout(&text, seed);
                // A shaper that reshapes what was there before, or goes back in the text.
                if rng.random_bool(0.1) {
                    let run = &mut layout.runs[0];
                    let mut glyphs = std::mem::take(&mut run.glyphs).into_vec();
                    let glyph = rng.random_range(0..glyphs.len());
                    glyphs[glyph].position.x += px(0.25);
                    run.glyphs = ShapedGlyphs::from_vec(glyphs);
                } else if rng.random_bool(0.1) {
                    let run = &mut layout.runs[0];
                    let mut glyphs = std::mem::take(&mut run.glyphs).into_vec();
                    let start = rng.random_range(0..glyphs.len());
                    let end = rng.random_range(start..=glyphs.len());
                    let mut indices = glyphs[start..end]
                        .iter()
                        .map(|glyph| glyph.index)
                        .collect::<Vec<_>>();
                    indices.reverse();
                    for (glyph, index) in glyphs[start..end].iter_mut().zip(indices) {
                        glyph.index = index;
                    }
                    run.glyphs = ShapedGlyphs::from_vec(glyphs);
                }
                let shared = SharedString::from(text.clone());
                let mut line = CachedLine::new(Arc::new(layout));
                let mut order = widths.clone();
                if rng.random_bool(0.5) {
                    order.reverse();
                }
                for width in order {
                    let wrap_width = px(width);
                    assert_eq!(
                        line.wrap(&shared, wrap_width, max_lines, &mut scratch),
                        reference_wrap_boundaries(&line.layout, &text, wrap_width, max_lines),
                        "{text:?} at {wrap_width:?}, max_lines {max_lines:?}",
                    );
                    wraps += 1;
                }
                // The cache keeps the last frame's line while the next is laid out.
                previous_line = Some(line);
                scratch.text_breaks.finish_frame();
                scratch.recent_wraps.finish_frame();
            }
            drop(previous_line);
        }
        let resumes = WRAP_RESUMES.get();
        // Narrow widths wrap inside the last word, which can still change, so they start over.
        assert!(resumes > wraps / 4, "{resumes} of {wraps} wraps resumed");
        assert!(resumes < wraps, "every wrap resumed");
    }

    /// A paragraph streamed into a text element a word per frame wraps and paints the same
    /// whether each frame's wrap goes on from the last one's or starts over.
    #[test]
    fn test_streamed_paragraph_wraps_and_paints_as_wrapped_from_the_start() {
        use crate::{
            Context, IntoElement, ParentElement as _, Render, Styled as _, TestAppContext, Window,
            div,
        };

        struct Paragraph(SharedString);

        impl Render for Paragraph {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().w(px(173.)).child(self.0.clone())
            }
        }

        const WORDS: &[&str] = &[
            "streamed",
            "words",
            "wrap",
            "a",
            "paragraph,",
            "and",
            "the",
            "rows",
            "before",
            "the",
            "last",
            "stay",
            "where",
            "they",
            "were",
            "(mostly).",
            "1.5",
        ];
        let frames = |cx: &mut TestAppContext| {
            let mut text = String::from("Lorem ipsum dolor sit amet ").repeat(10);
            let view = cx.add_window(|_, _| Paragraph(SharedString::from(text.clone())));
            let mut frames = Vec::new();
            for frame in 0..80 {
                text.push(' ');
                text.push_str(WORDS[frame % WORDS.len()]);
                let shared = SharedString::from(text.clone());
                view.update(cx, |paragraph, _, cx| {
                    paragraph.0 = shared.clone();
                    cx.notify();
                })
                .unwrap();
                cx.run_until_parked();
                view.update(cx, |_, window, _| {
                    let scene = &window.rendered_frame.scene;
                    let state = window.text_system().line_layout_cache.state.borrow();
                    let wraps = state
                        .previous_frame
                        .wrapped_lines
                        .iter()
                        .filter(|(key, _)| key.text == shared)
                        .map(|(key, layout)| (key.wrap_width, layout.wrap_boundaries.to_vec()))
                        .collect::<std::collections::BTreeMap<_, _>>();
                    assert!(!wraps.is_empty());
                    frames.push((
                        format!("{wraps:?}"),
                        format!("{:?}", scene.monochrome_sprites),
                    ));
                })
                .unwrap();
            }
            frames
        };

        let mut cx = TestAppContext::build_with_text_system(
            crate::TestDispatcher::new(0),
            None,
            Arc::new(crate::text_system::font_resolution_tests::CountingTextSystem::new(1)),
        );
        GROWN_LINES_DISABLED.set(true);
        let from_the_start = frames(&mut cx);
        GROWN_LINES_DISABLED.set(false);
        cx.quit();

        let mut cx = TestAppContext::build_with_text_system(
            crate::TestDispatcher::new(0),
            None,
            Arc::new(crate::text_system::font_resolution_tests::CountingTextSystem::new(1)),
        );
        WRAP_RESUMES.set(0);
        let resumed = frames(&mut cx);
        assert!(
            WRAP_RESUMES.get() > 40,
            "{} wraps resumed",
            WRAP_RESUMES.get()
        );
        cx.quit();

        assert!(from_the_start[0].1.len() > 100, "nothing painted");
        for (frame, (resumed, from_the_start)) in resumed.iter().zip(&from_the_start).enumerate() {
            assert_eq!(resumed, from_the_start, "frame {frame}");
        }
    }

    /// Long texts wrapped in an earlier frame and wrapped again at another width, as a
    /// pane being resized wraps them, keep none of those wraps, so they don't take the
    /// place of the last wrap of a paragraph streamed at a width that didn't change, which
    /// its next frame goes on from.
    #[test]
    fn test_texts_wrapped_again_keep_out_of_the_recent_wraps() {
        let runs = |text: &str| {
            [FontRun {
                len: text.len(),
                font_id: FontId(0),
            }]
        };
        let others = (0..MAX_RECENT_WRAPS)
            .map(|ix| format!("Paragraph {ix} that the pane shows. ").repeat(10))
            .collect::<Vec<_>>();
        assert!(others[0].len() >= MIN_GROWN_LINE_LEN);
        // How many of a streamed paragraph's wraps go on from the last frame's.
        let resumes = |resized: bool| {
            let cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
            let mut streamed = "Lorem ipsum dolor sit amet ".repeat(12);
            WRAP_RESUMES.set(0);
            for frame in 0..12 {
                // The pane is resized from the fourth frame on.
                let pane_width = if resized && frame >= 3 {
                    px(200. + frame as f32)
                } else {
                    px(200.)
                };
                for text in &others {
                    cache.layout_wrapped_line(
                        text.as_str(),
                        px(14.),
                        &runs(text),
                        Some(pane_width),
                        None,
                    );
                }
                streamed.push_str(" word");
                cache.layout_wrapped_line(
                    streamed.as_str(),
                    px(14.),
                    &runs(&streamed),
                    Some(px(300.)),
                    None,
                );
                if frame >= 3 {
                    let scratch = cache.wrap_scratch.borrow();
                    let kept = scratch
                        .recent_wraps
                        .wraps
                        .iter()
                        .filter(|wrap| others.iter().any(|text| wrap.text == text.as_str()))
                        .count();
                    assert_eq!(kept, 0, "frame {frame}, resized: {resized}");
                }
                cache.finish_frame();
            }
            WRAP_RESUMES.get()
        };
        let still = resumes(false);
        assert!(still > 4, "{still} wraps resumed");
        assert_eq!(resumes(true), still);
    }

    #[test]
    fn test_force_width_latin_unchanged() {
        let cell_width = px(8.);
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(8., 1), glyph_at(16., 2)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 8., 16.]);
    }

    #[test]
    fn test_force_width_combining_marks_not_advanced() {
        let cell_width = px(8.);
        // Simulates Thai "กี" — base consonant at x=0, combining vowel also at x=0
        let mut layout = make_layout(vec![
            glyph_at(0., 0), // ก (base)
            glyph_at(0., 3), // ี (combining mark, same x)
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0.]);
    }

    #[test]
    fn test_force_width_base_after_combining_mark() {
        let cell_width = px(8.);
        let mut layout = make_layout(vec![glyph_at(0., 0), glyph_at(0., 3), glyph_at(8., 6)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0., 8.]);
    }

    #[test]
    fn test_force_width_multiple_combining_marks() {
        let cell_width = px(8.);
        // Simulates "ก้" — base + vowel + tone mark (two combining marks stacked)
        let mut layout = make_layout(vec![
            glyph_at(0., 0), // ก (base)
            glyph_at(0., 3), // vowel (combining)
            glyph_at(0., 6), // tone mark (combining)
            glyph_at(8., 9), // next base
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0., 0., 0., 8.]);
    }

    #[test]
    fn test_force_width_corrects_drifted_base_positions() {
        let cell_width = px(8.);
        // Font metrics don't perfectly match cell grid — glyphs drift >1px from cell boundary
        let mut layout = make_layout(vec![
            glyph_at(0.5, 0),  // within 1px tolerance, kept as-is
            glyph_at(10.2, 1), // >1px off from 8.0, corrected
            glyph_at(19.8, 2), // >1px off from 16.0, corrected
        ]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0.5, 8., 16.]);
    }

    #[test]
    fn test_force_width_combining_mark_after_within_tolerance_base() {
        let cell_width = px(8.);
        // Base glyph is within 1px of grid so it keeps its shaped position.
        // The combining mark must align to the base's actual position, not the grid slot.
        let mut layout = make_layout(vec![glyph_at(0.5, 0), glyph_at(0.5, 3)]);

        apply_force_width_to_layout(&mut layout, cell_width);

        let positions = glyph_x_positions(&layout);
        assert_eq!(positions, vec![0.5, 0.5]);
    }

    #[test]
    fn test_wrap_ignores_the_sign_of_a_zero_wrap_width_in_the_cache() {
        let runs = [FontRun {
            len: 2,
            font_id: FontId(1),
        }];

        let cold_cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
        let cold = cold_cache.layout_wrapped_line("ab", px(0.), &runs, Some(px(0.)), None);

        let warm_cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
        warm_cache.layout_wrapped_line("ab", px(0.), &runs, Some(-px(0.)), None);
        let warm = warm_cache.layout_wrapped_line("ab", px(0.), &runs, Some(px(0.)), None);

        assert_eq!(warm.wrap_boundaries, cold.wrap_boundaries);
    }

    #[test]
    fn test_wrap_cache_distinguishes_max_lines() {
        let text = "one two three four five six";
        let runs = [FontRun {
            len: text.len(),
            font_id: FontId(1),
        }];
        let cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());

        let unclamped = cache.layout_wrapped_line(text, px(14.), &runs, Some(px(50.)), None);
        assert!(unclamped.wrap_boundaries.len() > 1);

        let clamped = cache.layout_wrapped_line(text, px(14.), &runs, Some(px(50.)), Some(1));
        assert!(clamped.wrap_boundaries.is_empty());
    }

    #[test]
    fn test_rewrapping_a_cached_line_matches_wrapping_it_cold() {
        let texts = [
            "",
            "a",
            "one two three four five six seven eight nine ten",
            "averyveryverylongwordwithoutanybreakopportunityatall and then some",
            "tabs\tand  double  spaces, commas,and-hyphens/slashes",
            "multi-byte: caf\u{e9} na\u{ef}ve \u{4f60}\u{597d}\u{4e16}\u{754c} \u{5e9}\u{5dc}\u{5d5}\u{5dd} 🙂 👨‍👩‍👧 done",
        ];
        let widths = [0., 13., 40., 97.5, 400.];
        // Wrapping each line at every width in turn finds its break opportunities left in
        // the scratch buffer; wrapping every line at one width in turn doesn't.
        for lines_first in [false, true] {
            let cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
            for frame in 0..3 {
                let mut wraps = Vec::new();
                for (text_ix, text) in texts.iter().enumerate() {
                    for (width_ix, width) in widths.iter().enumerate() {
                        for max_lines in [None, Some(1), Some(3)] {
                            let order = if lines_first {
                                (text_ix, width_ix)
                            } else {
                                (width_ix, text_ix)
                            };
                            wraps.push((order, *text, px(width + frame as f32), max_lines));
                        }
                    }
                }
                wraps.sort_by_key(|(order, ..)| *order);
                for (_, text, wrap_width, max_lines) in wraps {
                    let runs = [FontRun {
                        len: text.len(),
                        font_id: FontId(0),
                    }];
                    let wrap_width = Some(wrap_width);
                    let warm =
                        cache.layout_wrapped_line(text, px(14.), &runs, wrap_width, max_lines);
                    let cold =
                        LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default())
                            .layout_wrapped_line(text, px(14.), &runs, wrap_width, max_lines);
                    assert_eq!(
                        warm.wrap_boundaries, cold.wrap_boundaries,
                        "{text:?} at {wrap_width:?}, max_lines {max_lines:?}, frame {frame}",
                    );
                }
                // Lines wrapped at several widths keep their break opportunities.
                let state = cache.state.borrow();
                assert_eq!(state.current_frame.lines.len(), texts.len());
                assert!(
                    state
                        .current_frame
                        .lines
                        .values()
                        .all(|line| line.wrap_break_indices.is_some())
                );
                drop(state);
                cache.finish_frame();
            }
        }
    }

    #[test]
    fn test_a_line_wrapped_once_does_not_store_its_break_opportunities() {
        let text = "one two three four five six";
        let runs = [FontRun {
            len: text.len(),
            font_id: FontId(0),
        }];
        let cache = LineLayoutCache::new(Arc::new(NoopTextSystem::new()), Arc::default());
        let cached_breaks = || {
            let state = cache.state.borrow();
            let line = state.current_frame.lines.values().next().unwrap();
            line.wrap_break_indices.as_deref().map(<[usize]>::to_vec)
        };

        cache.layout_wrapped_line(text, px(14.), &runs, Some(px(50.)), None);
        assert_eq!(cached_breaks(), None);

        let mut scratch = WrapScratch::default();
        let mut expected = Vec::new();
        cache
            .layout_line(text, px(14.), &runs, None)
            .wrap_break_indices(
                text,
                LineWrapper::break_indices(text),
                &mut scratch.glyph_starts,
                &mut expected,
            );
        assert!(expected.len() > 2);
        cache.layout_wrapped_line(text, px(14.), &runs, Some(px(60.)), None);
        assert_eq!(cached_breaks(), Some(expected));
    }
}

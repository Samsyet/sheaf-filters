//! Minimal SVG line/dot charts for the examples (built on `plotters`).
//!
//! Colours follow a fixed categorical order (blue, orange, aqua) and at most
//! three series are drawn per panel, so every figure stays readable in
//! greyscale-ish and colour-blind viewing; text uses neutral inks only.

use plotters::prelude::*;

const PALETTE: [RGBColor; 3] = [
    RGBColor(0x25, 0x7d, 0xe0),
    RGBColor(0xf4, 0x72, 0x30),
    RGBColor(0x00, 0xb8, 0x94),
];
const TEXT: RGBColor = RGBColor(0x19, 0x19, 0x19);
const TEXT2: RGBColor = RGBColor(0x66, 0x66, 0x66);
const GRID: RGBColor = RGBColor(0xe6, 0xe6, 0xe6);
const AXIS: RGBColor = RGBColor(0xb0, 0xb0, 0xb0);

/// How a series is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mark {
    /// A 2 px line.
    Line,
    /// Dots with a white ring.
    Dots,
}

/// One named data series.
#[derive(Debug, Clone)]
pub struct Series {
    /// Legend name.
    pub name: String,
    /// `(x, y)` points.
    pub points: Vec<(f64, f64)>,
    /// Mark type.
    pub mark: Mark,
}

impl Series {
    /// Convenience constructor.
    pub fn new(name: &str, points: Vec<(f64, f64)>, mark: Mark) -> Self {
        Self {
            name: name.to_string(),
            points,
            mark,
        }
    }
}

/// One chart panel.
#[derive(Debug, Clone, Default)]
pub struct Panel {
    /// Panel title.
    pub title: String,
    /// X axis label.
    pub x_label: String,
    /// Y axis label.
    pub y_label: String,
    /// Up to three series.
    pub series: Vec<Series>,
}

/// Writes panels stacked vertically into one SVG file.
pub fn save_svg(
    path: &str,
    size: (u32, u32),
    panels: &[Panel],
) -> Result<(), Box<dyn std::error::Error>> {
    let root = SVGBackend::new(path, size).into_drawing_area();
    root.fill(&WHITE)?;
    let areas = root.split_evenly((panels.len(), 1));
    for (area, p) in areas.iter().zip(panels) {
        assert!(
            p.series.len() <= PALETTE.len(),
            "at most three series per panel"
        );
        let pts = p.series.iter().flat_map(|s| s.points.iter());
        let (mut x0, mut x1, mut y0, mut y1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
        for &(x, y) in pts {
            x0 = x0.min(x);
            x1 = x1.max(x);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
        let pad = ((y1 - y0) * 0.08).max(1e-9);
        // with a legend, keep a band above the data free for it
        let top = if p.series.len() > 1 {
            (y1 - y0) * 0.12 * p.series.len() as f64
        } else {
            0.0
        };
        let (y0, y1) = (y0 - pad, y1 + pad + top);
        let mut chart = ChartBuilder::on(area)
            .caption(&p.title, ("sans-serif", 17).into_font().color(&TEXT))
            .margin(14)
            .x_label_area_size(42)
            .y_label_area_size(62)
            .build_cartesian_2d(x0..x1, y0..y1)?;
        chart
            .configure_mesh()
            .x_desc(p.x_label.as_str())
            .y_desc(p.y_label.as_str())
            .axis_style(AXIS)
            .bold_line_style(GRID)
            .light_line_style(TRANSPARENT)
            .label_style(("sans-serif", 13).into_font().color(&TEXT2))
            .axis_desc_style(("sans-serif", 14).into_font().color(&TEXT2))
            .draw()?;
        for (k, s) in p.series.iter().enumerate() {
            let col = PALETTE[k];
            match s.mark {
                Mark::Line => {
                    chart
                        .draw_series(LineSeries::new(
                            s.points.iter().copied(),
                            col.stroke_width(2),
                        ))?
                        .label(s.name.as_str())
                        .legend(move |(x, y)| {
                            PathElement::new(vec![(x, y), (x + 18, y)], col.stroke_width(2))
                        });
                }
                Mark::Dots => {
                    chart
                        .draw_series(s.points.iter().map(|&q| Circle::new(q, 6, WHITE.filled())))?;
                    chart
                        .draw_series(s.points.iter().map(|&q| Circle::new(q, 4, col.filled())))?
                        .label(s.name.as_str())
                        .legend(move |(x, y)| Circle::new((x + 9, y), 4, col.filled()));
                }
            }
        }
        if p.series.len() > 1 {
            chart
                .configure_series_labels()
                .position(SeriesLabelPosition::UpperRight)
                .background_style(WHITE.mix(0.92))
                .border_style(GRID)
                .label_font(("sans-serif", 13).into_font().color(&TEXT))
                .draw()?;
        }
    }
    root.present()?;
    Ok(())
}

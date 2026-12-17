//! Oriented 1-dimensional simplicial complexes (graphs).
//!
//! Essl's filters live on *line complexes*: 0-simplices (sample instants) glued
//! along 1-simplices (the passage from one sample to the next). Nothing here
//! stores positions or spacing: the complex is pure topology. Orientation of an
//! edge `(tail, head)` is the direction of time.

use crate::{Error, Result, numerical_rank};
use nalgebra::DMatrix;

/// A finite oriented 1-dimensional simplicial complex.
#[derive(Debug, Clone, PartialEq)]
pub struct Complex {
    n_vertices: usize,
    edges: Vec<(usize, usize)>,
}

impl Complex {
    /// Builds a complex from a vertex count and oriented edges `(tail, head)`.
    ///
    /// Self-loops are rejected: a 1-simplex has two distinct boundary points.
    pub fn new(n_vertices: usize, edges: Vec<(usize, usize)>) -> Result<Self> {
        for &(t, h) in &edges {
            if t >= n_vertices || h >= n_vertices {
                return Err(Error::Invalid(format!(
                    "edge ({t},{h}) refers to a vertex outside 0..{n_vertices}"
                )));
            }
            if t == h {
                return Err(Error::Invalid(format!("edge ({t},{h}) is a self-loop")));
            }
        }
        Ok(Self { n_vertices, edges })
    }

    /// The line complex `0 → 1 → … → n-1`.
    pub fn line(n: usize) -> Self {
        Self {
            n_vertices: n,
            edges: (1..n).map(|k| (k - 1, k)).collect(),
        }
    }

    /// The cycle `0 → 1 → … → n-1 → 0` (needs `n ≥ 2`).
    pub fn cycle(n: usize) -> Result<Self> {
        if n < 2 {
            return Err(Error::Invalid("a cycle needs at least 2 vertices".into()));
        }
        let mut edges: Vec<_> = (1..n).map(|k| (k - 1, k)).collect();
        edges.push((n - 1, 0));
        Ok(Self {
            n_vertices: n,
            edges,
        })
    }

    /// Number of 0-simplices.
    pub fn n_vertices(&self) -> usize {
        self.n_vertices
    }

    /// Number of 1-simplices.
    pub fn n_edges(&self) -> usize {
        self.edges.len()
    }

    /// The oriented edges `(tail, head)`.
    pub fn edges(&self) -> &[(usize, usize)] {
        &self.edges
    }

    /// Boundary operation of Essl's Definition 3.1 for an edge: its ordered
    /// pair of vertices.
    pub fn boundary(&self, edge: usize) -> (usize, usize) {
        self.edges[edge]
    }

    /// Face operation of Definition 3.1 for a vertex: the edges it bounds.
    pub fn faces(&self, vertex: usize) -> Vec<usize> {
        (0..self.edges.len())
            .filter(|&e| self.edges[e].0 == vertex || self.edges[e].1 == vertex)
            .collect()
    }

    /// The simplicial coboundary (signed incidence) matrix, `E × V`:
    /// row `e` has `-1` at the tail and `+1` at the head.
    pub fn incidence(&self) -> DMatrix<f64> {
        let mut m = DMatrix::zeros(self.edges.len(), self.n_vertices);
        for (e, &(t, h)) in self.edges.iter().enumerate() {
            m[(e, t)] = -1.0;
            m[(e, h)] = 1.0;
        }
        m
    }

    /// Betti numbers `(β₀, β₁)`: connected components and independent loops.
    ///
    /// These are the cohomology dimensions of the *constant* sheaf ℝ, which is
    /// what every filter sheaf degenerates to when its state is one-dimensional
    /// and all maps are the identity.
    pub fn betti(&self) -> (usize, usize) {
        let r = numerical_rank(&self.incidence());
        (self.n_vertices - r, self.edges.len() - r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn betti_numbers() {
        assert_eq!(Complex::line(10).betti(), (1, 0));
        assert_eq!(Complex::cycle(7).unwrap().betti(), (1, 1));
        // two triangles sharing an edge, plus an isolated vertex
        let c = Complex::new(5, vec![(0, 1), (1, 2), (2, 0), (1, 3), (3, 2)]).unwrap();
        assert_eq!(c.betti(), (2, 2));
    }

    #[test]
    fn rejects_bad_edges() {
        assert!(Complex::new(3, vec![(0, 3)]).is_err());
        assert!(Complex::new(3, vec![(1, 1)]).is_err());
    }
}

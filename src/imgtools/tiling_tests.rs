//! Tests of the tiling planner, the blend weights and the stitcher. Planted defects 5, 6 and 7 are caught here.

use super::tiling::*;

#[test]
fn a56_imgtools_tiles_cover_the_axis_exactly() {
    for n in 1..160usize {
        for tile in [1usize, 2, 5, 16, 32, 33, 64] {
            for ov in [0usize, 1, 4, 15] {
                if ov >= tile {
                    continue;
                }
                let v = plan_axis(n, tile, ov).unwrap();
                assert_eq!(v[0], 0, "n={n} tile={tile} ov={ov}");
                if n <= tile {
                    assert_eq!(v, vec![0]);
                    continue;
                }
                // strictly increasing, inside the axis, no gap between two tiles, the last one ends at the last pixel
                for k in 1..v.len() {
                    assert!(v[k] > v[k - 1], "n={n} tile={tile} ov={ov} {v:?}");
                    assert!(v[k] <= v[k - 1] + tile - ov, "gap: n={n} tile={tile} ov={ov} {v:?}");
                }
                assert_eq!(*v.last().unwrap() + tile, n, "the last tile must end at n: n={n} tile={tile} ov={ov} {v:?}");
            }
        }
    }
}

#[test]
fn a56_imgtools_planner_refuses_bad_arguments() {
    assert!(plan_axis(0, 8, 2).is_err());
    assert!(plan_axis(10, 0, 0).is_err());
    assert!(plan_axis(10, 8, 8).is_err());
    assert!(plan_axis(10, 8, 9).is_err());
}

#[test]
fn a56_imgtools_known_plan() {
    assert_eq!(plan_axis(100, 32, 8).unwrap(), vec![0, 24, 48, 68]);
    assert_eq!(plan_axis(64, 32, 0).unwrap(), vec![0, 32]);
}

#[test]
fn a56_imgtools_plan_never_makes_a_tile_larger_than_the_picture() {
    let p = Plan::new(20, 10, 64, 16, 4, None).unwrap();
    assert_eq!((p.tw, p.th), (20, 10));
    assert_eq!(p.count(), 1);
    let p = Plan::new(200, 100, 64, 16, 4, None).unwrap();
    assert_eq!((p.tw, p.th), (64, 64));
    assert_eq!(p.count(), p.xs.len() * p.ys.len());
    // a network of a fixed size: the tile is that size even when the picture is smaller
    let p = Plan::new(10, 7, 64, 16, 4, Some((16, 16))).unwrap();
    assert_eq!((p.tw, p.th, p.count()), (16, 16, 1));
}

#[test]
fn a56_imgtools_weights_of_two_neighbours_sum_to_one_over_their_overlap() {
    for scale in [1usize, 4] {
        // 50 pixels, tiles of 32 overlapping by 14: starts 0 and 18
        let starts = plan_axis(50, 32, 14).unwrap();
        assert_eq!(starts, vec![0, 18]);
        let (w0, w1) = (axis_window(&starts, 0, 32, scale), axis_window(&starts, 1, 32, scale));
        assert_eq!(w0.len(), 32 * scale);
        let ov = 14 * scale;
        for j in 0..ov {
            let a = w0[(18 * scale) + j]; // the pixel j of the overlap, seen from tile 0
            let b = w1[j]; // and from tile 1
            assert!((a + b - 1.0).abs() < 1e-5, "scale {scale} pixel {j}: {a} + {b}");
        }
    }
}

#[test]
fn a56_imgtools_weights_have_no_ramp_at_the_border_of_the_picture() {
    let starts = plan_axis(50, 32, 14).unwrap();
    let w0 = axis_window(&starts, 0, 32, 1);
    let w1 = axis_window(&starts, 1, 32, 1);
    assert_eq!(w0[0], 1.0);
    assert_eq!(w1[31], 1.0);
    assert_eq!(w0[5], 1.0);
    // the ramps are strictly between 0 and 1 and monotone
    assert!(w0[31] > 0.0 && w0[31] < 0.1);
    assert!(w0[20] > w0[25]);
    assert!(w1[0] > 0.0 && w1[0] < 0.1);
}

#[test]
fn a56_imgtools_stitcher_of_constant_tiles_is_constant_everywhere() {
    // every tile outputs 0.4: wherever tiles overlap the weighted mean must still be 0.4 (a missing normalisation doubles the overlaps)
    let (w, h, scale) = (70usize, 45usize, 2usize);
    let plan = Plan::new(w, h, 32, 8, scale, None).unwrap();
    assert!(plan.count() > 4);
    let mut st = Stitcher::new(w * scale, h * scale);
    let (tow, toh) = (plan.tw * scale, plan.th * scale);
    let tile = vec![0.4f32; 3 * tow * toh];
    for (ky, &y0) in plan.ys.iter().enumerate() {
        for (kx, &x0) in plan.xs.iter().enumerate() {
            st.add(x0 * scale, y0 * scale, &tile, tow, toh, tow, toh, &plan.weights_x(kx), &plan.weights_y(ky)).unwrap();
        }
    }
    assert!(st.min_weight() > 0.0);
    let out = st.finish().unwrap();
    assert_eq!(out.len(), w * scale * h * scale * 3);
    assert!(out.iter().all(|&v| v == 102), "an overlap came out different");
}

#[test]
fn a56_imgtools_stitcher_refuses_a_picture_with_a_pixel_no_tile_reached() {
    let mut st = Stitcher::new(8, 8);
    let tile = vec![1.0f32; 3 * 4 * 4];
    let w = vec![1.0f32; 4];
    st.add(0, 0, &tile, 4, 4, 4, 4, &w, &w).unwrap();
    assert!(st.finish().is_err());
}

#[test]
fn a56_imgtools_stitcher_checks_sizes() {
    let mut st = Stitcher::new(8, 8);
    let w = vec![1.0f32; 4];
    assert!(st.add(0, 0, &[0.0; 5], 4, 4, 4, 4, &w, &w).is_err()); // wrong tile length
    assert!(st.add(6, 0, &vec![0.0; 48], 4, 4, 4, 4, &w, &w).is_err()); // falls outside
}

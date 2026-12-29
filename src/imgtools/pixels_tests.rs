//! Exact tests of the pure pixel functions. Planted defects 1 to 4 are caught here (see `mod.rs` and `pipeline_tests.rs`).

use super::pixels::*;
use super::U2_SIDE;
use crate::v1_images::Rgb;

fn img(w: usize, h: usize, f: impl Fn(usize, usize) -> [u8; 3]) -> Rgb {
    let mut data = Vec::with_capacity(w * h * 3);
    for y in 0..h {
        for x in 0..w {
            data.extend_from_slice(&f(x, y));
        }
    }
    Rgb { w, h, data }
}

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-5
}

#[test]
fn a56_imgtools_resize_plane_is_the_identity_at_the_same_size() {
    let src: Vec<f32> = (0..12).map(|v| v as f32).collect();
    assert_eq!(resize_plane(&src, 4, 3, 4, 3), src);
}

#[test]
fn a56_imgtools_resize_plane_keeps_a_constant_plane_constant() {
    let src = vec![0.75f32; 7 * 5];
    for (dw, dh) in [(3, 2), (14, 10), (320, 320), (1, 1)] {
        let out = resize_plane(&src, 7, 5, dw, dh);
        assert_eq!(out.len(), dw * dh);
        assert!(out.iter().all(|&v| close(v, 0.75)), "{dw}x{dh}");
    }
}

#[test]
fn a56_imgtools_resize_plane_bilinear_values_2x2_to_4x4() {
    // [[0,1],[2,3]] = x + 2y; the half-pixel rule puts the output columns at 0, 0.25, 0.75 and 1 (the edge is repeated)
    let src = [0.0f32, 1.0, 2.0, 3.0];
    let out = resize_plane(&src, 2, 2, 4, 4);
    let t = [0.0f32, 0.25, 0.75, 1.0];
    for y in 0..4 {
        for x in 0..4 {
            assert_eq!(out[y * 4 + x], t[x] + 2.0 * t[y], "({x},{y})");
        }
    }
}

#[test]
fn a56_imgtools_u2net_input_normalises_each_channel_in_rgb_order() {
    // a uniform picture (51, 102, 204): after the division by the largest value the channels are 0.25, 0.5 and 1.0
    let im = img(8, 6, |_, _| [51, 102, 204]);
    let v = u2net_input(&im);
    let plane = U2_SIDE * U2_SIDE;
    assert_eq!(v.len(), 3 * plane);
    let want = [(0.25f32 - 0.485) / 0.229, (0.5f32 - 0.456) / 0.224, (1.0f32 - 0.406) / 0.225];
    for c in 0..3 {
        for at in [0, plane / 2, plane - 1] {
            assert!(close(v[c * plane + at], want[c]), "channel {c} at {at}: {} != {}", v[c * plane + at], want[c]);
        }
    }
}

#[test]
fn a56_imgtools_u2net_input_scales_by_the_largest_value_of_the_picture() {
    // the same picture twice as bright gives the same input (the division by the maximum)
    let a = img(5, 5, |x, _| [10 + x as u8 * 10, 20, 30]);
    let b = img(5, 5, |x, _| [20 + x as u8 * 20, 40, 60]);
    let (va, vb) = (u2net_input(&a), u2net_input(&b));
    assert!(va.iter().zip(&vb).all(|(p, q)| close(*p, *q)));
}

#[test]
fn a56_imgtools_normalise_mask_is_min_max() {
    assert_eq!(normalise_mask(&[2.0, 4.0, 6.0, 10.0], 2).unwrap(), vec![0.0, 0.25, 0.5, 1.0]);
    assert_eq!(normalise_mask(&[3.0; 4], 2).unwrap(), vec![0.0; 4]); // no range: nothing is foreground
    assert!(normalise_mask(&[1.0, 2.0, 3.0], 2).is_err());
    assert!(normalise_mask(&[1.0, f32::NAN, 3.0, 4.0], 2).is_err());
}

#[test]
fn a56_imgtools_alpha_is_resized_back_to_the_picture_and_not_inverted() {
    // a mask that is all foreground: every pixel of a 3 x 3 picture is opaque, and there are 9 of them
    let a = alpha_for(&[1.0; 4], 2, 3, 3);
    assert_eq!(a, vec![255u8; 9]);
    let z = alpha_for(&[0.0; 4], 2, 5, 2);
    assert_eq!(z, vec![0u8; 10]);
}

#[test]
fn a56_imgtools_alpha_follows_the_mask_across_the_picture() {
    // left column foreground, right column background, picture 4 x 1
    let a = alpha_for(&[1.0, 0.0, 1.0, 0.0], 2, 4, 1);
    assert_eq!(a.len(), 4);
    assert_eq!(a[0], 255);
    assert_eq!(a[3], 0);
    assert!(a[1] > a[2], "monotone across the edge: {a:?}");
}

#[test]
fn a56_imgtools_compose_rgba_exact_bytes() {
    let im = img(2, 1, |x, _| if x == 0 { [1, 2, 3] } else { [4, 5, 6] });
    assert_eq!(compose_rgba(&im, &[10, 20]).unwrap(), vec![1, 2, 3, 10, 4, 5, 6, 20]);
    assert_eq!(compose_rgba(&im, &[0, 20]).unwrap(), vec![0, 0, 0, 0, 4, 5, 6, 20], "a removed pixel keeps no colour");
    assert!(compose_rgba(&im, &[10]).is_err());
}

#[test]
fn a56_imgtools_esrgan_tile_input_is_rgb_nchw_in_0_1() {
    // 3 x 2 picture, every pixel a different colour: r = 10 * (x + 1), g = 100 + y, b = 200
    let im = img(3, 2, |x, y| [10 * (x as u8 + 1), 100 + y as u8, 200]);
    let t = esrgan_tile_input(&im, 1, 0, 2, 2);
    assert_eq!(t.len(), 12);
    // channel 0 (red), rows y = 0, 1, columns x = 1, 2
    assert_eq!(&t[0..4], &[20.0 / 255.0, 30.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0]);
    // channel 1 (green)
    assert_eq!(&t[4..8], &[100.0 / 255.0, 100.0 / 255.0, 101.0 / 255.0, 101.0 / 255.0]);
    // channel 2 (blue)
    assert!(t[8..12].iter().all(|&v| v == 200.0 / 255.0));
}

#[test]
fn a56_imgtools_esrgan_tile_input_repeats_the_edge_outside_the_picture() {
    let im = img(2, 2, |x, y| [x as u8 * 100, y as u8 * 100, 0]);
    // a 3 x 3 tile whose corner is the last pixel: everything is that pixel
    let t = esrgan_tile_input(&im, 1, 1, 3, 3);
    assert!(t[0..9].iter().all(|&v| v == 100.0 / 255.0));
    assert!(t[9..18].iter().all(|&v| v == 100.0 / 255.0));
}

#[test]
fn a56_imgtools_to_u8_clamps_and_rounds() {
    assert_eq!(to_u8(-1.0), 0);
    assert_eq!(to_u8(0.0), 0);
    assert_eq!(to_u8(1.0), 255);
    assert_eq!(to_u8(7.0), 255);
    assert_eq!(to_u8(0.5), 128);
}

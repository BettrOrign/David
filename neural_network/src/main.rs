use rand::{Rng, RngExt};
use std::error::Error;

struct NeuralNetwork {
    // weights between layers
    in_hid_w: Vec<f32>,
    hid_out_w: Vec<f32>,

    // biases
    hid_b: Vec<f32>,
    out_b: Vec<f32>,
}

impl NeuralNetwork {
    fn new(inp: usize, hid: usize, out: usize) -> Self {
        let mut rng = rand::rng(); // Note: use rand::thread_rng() if on rand < 0.9

        let mut net = Self {
            in_hid_w: vec![0.0; inp * hid],
            hid_out_w: vec![0.0; hid * out],
            hid_b: vec![0.0; hid],
            out_b: vec![0.0; out],
        };

        for weight in &mut net.in_hid_w {
            *weight = rng.random_range(-1.0..1.0);
        }

        for weight in &mut net.hid_out_w {
            *weight = rng.random_range(-1.0..1.0);
        }

        net
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let net = NeuralNetwork::new(784, 64, 10);
    println!("{}", net.in_hid_w.len());
    for i in 0..20 {
        println!("{}", net.in_hid_w[i]);
    }
    Ok(())
}

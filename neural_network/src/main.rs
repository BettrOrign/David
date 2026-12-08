use rand::{RngExt};
use std::error::Error;

struct NeuralNetwork {
    // weights between layers
    input: usize,
    hidden: usize,
    output: usize,
    in_hid_w: Vec<f32>,
    hid_out_w: Vec<f32>,

    // biases
    hid_b: Vec<f32>,
    out_b: Vec<f32>,
}

impl NeuralNetwork {
    fn new(inp: usize, hid: usize, out: usize) -> Self {
        let mut net = Self {
            input: inp,
            hidden: hid,
            output: out,
            in_hid_w: vec![0.0; inp * hid],
            hid_out_w: vec![0.0; hid * out],
            hid_b: vec![0.0; hid],
            out_b: vec![0.0; out],
        };

        for _ in 0..4 {
            Self::fill_array(&mut net.in_hid_w, -1.0, 1.0);
            Self::fill_array(&mut net.hid_out_w, -1.0, 1.0);
            Self::fill_array(&mut net.hid_b, -1.0, 1.0);
            Self::fill_array(&mut net.out_b, -1.0, 1.0);
        }

        net
    }

    fn fill_array(arr: &mut Vec<f32>, min: f32, max: f32) {
        let mut rng = rand::rng(); // Note: use rand::thread_rng() if on rand < 0.9
        for value in arr.iter_mut() {
            *value = rng.random_range(min..max);
        }
    }
    fn feed_forward(&self, input: &Vec<f32>) -> Vec<f32> {
        let mut hidden = vec![0.0; self.hidden];
        for h in 0..self.hidden{
            let mut sum = self.hid_b[h];
            for i in 0..input.len() {
                sum += input[i] * self.in_hid_w[h * self.input + i];
            };
            hidden[h] = sum.max(0.0);
        };

        let mut output = vec![0.0; self.output];
        for o in 0..self.output{
            let mut sum = self.out_b[o];
            for i in 0..self.hidden {
                sum += hidden[i] * self.hid_out_w[o * hidden.len() + i];
            };
            output[o] = sum;
        };
        output
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let input = vec![0.0f32; 784];
    let net = NeuralNetwork::new(784, 64, 10);
    println!("{:?}", net.feed_forward(&input));
    Ok(())
}

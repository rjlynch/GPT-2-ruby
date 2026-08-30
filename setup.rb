require 'httparty'
require 'debug'

required = [
  # [
  #   "weights/gpt2-small-124M.safetensors",
  #   "https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-small-124M.safetensors"
  # ],
  [
    "weights/gpt2-medium-355M.safetensors",
    "https://huggingface.co/rasbt/gpt2-from-scratch-pytorch/resolve/main/gpt2-medium-355M.safetensors"
  ],
  [
    "data/instructions-data.json",
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/ch07/01_main-chapter-code/instruction-data.json"
  ]
]


required.each do |path, source|
  unless File.exist?(path)
    response = HTTParty.get(source)

    if response.success?
      File.write(path, response.body)
    else
      raise "HTTP ERROR: #{response.code}\n#{response.body}"
    end
  end
end

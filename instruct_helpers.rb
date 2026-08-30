module InstructHelpers
  extend self

  def format_input(entry)
    instruction_text = "Below is an instruction that describes a task. " \
      "Write a response that appropriately completes the request." \
      "\n\n### Instruction:\n#{entry['instruction']}"

    if entry['input'] && !entry['input'].empty?
      input_text = "\n\n### Input:\n#{entry['input']}"
    else
      input_text = ""
    end

    instruction_text + input_text
  end
end

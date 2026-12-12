# A Practical Guide to PyTorch Hooks

## 1. The basic rule

A hook must respect the structure of the data it receives and returns.

-   A **forward hook** receives the module's output. If it modifies that
    output, it must return the expected output structure.
-   A **forward pre-hook** receives the module's inputs. If it modifies
    those inputs, it must return the expected input structure.

A module may return a tensor, a tuple, a list, a dictionary, or another
structured object. Do not assume that every transformer component
returns a tensor.

## 2. Inspect the module first

Before writing a hook, identify the exact module you want to intervene
on:

``` python
layer = model.distilbert.transformer.layer[layer_idx]
attention = layer.attention
mlp = layer.ffn
```

Inspect its structure:

``` python
print(layer)
print(attention)
print(mlp)
```

This shows which submodules exist and how they are arranged.

Then inspect the declared forward signature:

``` python
import inspect

print(inspect.signature(attention.forward))
```

The signature tells you which arguments the module declares and may
include a return-type annotation. These annotations are useful clues,
but they are not definitive: they can be missing, broad, or inaccurate.

### Observe the actual output

When in doubt, temporarily attach a forward hook and inspect the output
at runtime:

``` python
def inspect_output(module, inputs, output):
    print("Output type:", type(output))

    if isinstance(output, (tuple, list)):
        print("Number of elements:", len(output))
        for i, item in enumerate(output):
            print(i, type(item), getattr(item, "shape", None))
    else:
        print("Output shape:", getattr(output, "shape", None))

handle = attention.register_forward_hook(inspect_output)

with torch.no_grad():
    _ = model(**batch)

handle.remove()
```

Use a representative input and run the model normally. This reveals the
structure actually produced by that module in the current
implementation.

## 3. Why are module inputs often tuples?

PyTorch hooks conventionally receive positional arguments grouped into a
tuple.

For example, suppose a module is called like this:

``` python
output = module(hidden_states, attention_mask)
```

A forward hook receives those positional arguments as:

``` python
inputs == (hidden_states, attention_mask)
```

Therefore:

``` python
inputs[0]  # hidden_states
inputs[1]  # attention_mask
```

Even if a module receives only one positional argument, the hook
receives it inside a one-element tuple:

``` python
inputs == (hidden_states,)
```

This is why hook code often accesses `inputs[0]`.

The output is different: it has the structure defined by the module's
`forward()` method. It might be a tensor or a tuple, for example.

## 4. Understanding tuple replacement

Consider:

``` python
return (context,) + inputs[1:]
```

This expression has two parts.

**First: `(context,)` creates a one-element tuple.**

The comma is essential:

``` python
(context)   # just context, usually a tensor
(context,)  # a tuple containing context
```

**Second: `inputs[1:]` takes a slice of the original tuple.**

It means: take every element from index 1 onwards, leaving out the first
element.

For example:

``` python
inputs = (hidden_states, attention_mask, position_ids)
```

Then:

``` python
inputs[1:]
# (attention_mask, position_ids)
```

Finally, `+` concatenates the two tuples:

``` python
(context,) + inputs[1:]
# (context, attention_mask, position_ids)
```

In other words, this creates a new tuple in which the first input has
been replaced by `context`, while all remaining inputs are preserved.

This is useful in a **forward pre-hook** when the goal is to modify only
the first argument without discarding the others.

## 5. The same principle applies to forward-hook outputs

Suppose a module returns:

``` python
outputs = (context, attention_weights)
```

To replace the first element while preserving the rest:

``` python
return (new_context,) + outputs[1:]
```

This is exactly the same operation as with `inputs`, but it is applied
to the module's output tuple.

For example, a layer-bypass hook might use:

``` python
def bypass_layer(module, inputs, outputs):
    layer_input = inputs[0]

    if isinstance(outputs, tuple):
        return (layer_input,) + outputs[1:]

    return layer_input
```

This assumes that the first output element is the main hidden-state
output. It preserves any additional output elements, such as attention
weights, if present.

**Important:** only use this pattern when replacing the first element is
appropriate for that module's output contract. If the module returns a
tensor, return a tensor. If it returns a tuple with a different
structure, handle that structure accordingly.

## 6. Common hook patterns

For a module whose output is a tensor:

``` python
def zero_output(module, inputs, output):
    return torch.zeros_like(output)
```

For a module whose output is a tuple, with the target tensor in its
first position:

``` python
def zero_first_output(module, inputs, output):
    return (torch.zeros_like(output[0]),) + output[1:]
```

For a pre-hook that replaces the first positional input:

``` python
def replace_first_input(module, inputs):
    new_input = torch.zeros_like(inputs[0])
    return (new_input,) + inputs[1:]
```

For a pre-hook that modifies an input tensor in place conceptually, but
avoids mutating the original tensor:

``` python
def modify_first_input(module, inputs):
    new_input = inputs[0].clone()
    new_input[..., 0] = 0
    return (new_input,) + inputs[1:]
```

The last two examples return a tuple because a forward pre-hook must
return the modified positional arguments as a tuple.

## 7. A short checklist

Before implementing a hook:

1.  **Locate the target module:** inspect the model's module tree with
    `print(module)`.
2.  **Inspect its forward method:** use `inspect.signature()` and, if
    useful, `inspect.getsource()`.
3.  **Observe runtime behaviour:** temporarily print the types and
    shapes of its inputs and outputs.
4.  **Choose the right hook:** use a forward pre-hook to modify inputs;
    use a forward hook to modify outputs.
5.  **Preserve the structure:** return a tensor if the relevant value is
    a tensor; return a tuple if you are replacing elements of a tuple.
6.  **Preserve untouched elements:** use `(new_first,) + original[1:]`
    when replacing only the first element of a tuple.
7.  **Remove the hook afterwards:** use the handle returned by
    `register_forward_hook()` or `register_forward_pre_hook()` and call
    `handle.remove()`.

The central idea is simple: **a hook changes what flows into or out of a
module, but it should not accidentally change the format in which that
information is passed.**


## 8. Forward hook or forward pre-hook: which one should I use?

Think of a module as a processing unit:

```text
Input  ──>  [ MODULE: forward() ]  ──>  Output
   ^                                  ^
   |                                  |
forward pre-hook                 forward hook
```

A **forward pre-hook** runs immediately before the module's `forward()` method. It lets you inspect or modify what the module is about to receive.

A **forward hook** runs immediately after the module's `forward()` method. It lets you inspect or modify what the module has just produced.

### The decision rule

Ask yourself:

- Do I want to change what this module processes? Use a **forward pre-hook**.
- Do I want to change what this module contributes to the next operation? Use a **forward hook**.

This is about the location of the intervention, not the type of module. Both kinds of hook can be used with attention modules, MLPs, transformer blocks, and other PyTorch modules.

### Example A: modify the module's input

Suppose an MLP receives a hidden-state tensor. To zero selected dimensions before the MLP processes it:

```python
def modify_mlp_input(module, inputs):
    hidden_states = inputs[0].clone()
    hidden_states[..., dimensions_to_ablate] = 0

    return (hidden_states,) + inputs[1:]

handle = mlp.register_forward_pre_hook(modify_mlp_input)
```

The MLP now performs its normal computation on the modified input.

### Example B: modify the module's output

To let the MLP process its normal input, but suppress its entire output:

```python
def ablate_mlp_output(module, inputs, output):
    return torch.zeros_like(output)

handle = mlp.register_forward_hook(ablate_mlp_output)
```

The MLP performs its computation, but the next operation receives a zeroed MLP output.

### Example C: why attention-head ablation may use a pre-hook

In DistilBERT, the attention output projection (`attention.out_lin`) receives the concatenated context vectors from all attention heads. To suppress one head before the output projection combines those vectors, use a forward pre-hook on `out_lin`:

```python
def ablate_head_input(module, inputs):
    context = inputs[0].clone()
    context[..., head_start:head_end] = 0

    return (context,) + inputs[1:]

handle = attention.out_lin.register_forward_pre_hook(ablate_head_input)
```

This intervenes at the input to the output projection, where the individual head contributions are still represented in separate slices. A forward hook on `out_lin`, by contrast, would intervene after the projection has already combined them.

This example depends on the architecture's tensor layout: inspect the attention implementation before assuming that head outputs occupy contiguous slices.

### A useful distinction: the intervention target versus the hook location

The component you want to study and the module on which you register the hook do not have to be identical.

For example, the target may be an individual attention head, but the practical intervention point may be a pre-hook on the output projection. The reason is that this is where the head's contribution can be isolated and modified.

Likewise, you may want to suppress an entire sublayer and place a forward hook on that sublayer's module output.

### Quick reference

| What you want to do | Typical hook |
|---|---|
| Change the representation entering a module | Forward pre-hook |
| Suppress or modify a module's contribution after computation | Forward hook |
| Change selected attention-head inputs before an output projection | Forward pre-hook on the projection |
| Zero an MLP's intermediate activations | Forward hook on the activation module |
| Suppress the output of an entire MLP sublayer | Forward hook on the MLP module |
| Bypass a transformer block by replacing its output with its input | Forward hook on the block |

These are typical choices, not universal rules. The right location depends on where the quantity you want to manipulate exists in the computation.

### Practical notes

- A pre-hook registered with `register_forward_pre_hook()` receives positional inputs as a tuple. To change them, return a tuple containing the modified arguments.
- A forward hook registered with `register_forward_hook()` receives the output. Return the modified output in the structure expected by the module.
- Both hooks run during the normal forward pass; neither changes the module's learned weights.
- A hook does not need to modify anything. It can also be used simply to inspect inputs or outputs.
- Keep the returned hook handle and call `handle.remove()` when the intervention is finished.

**In short:** use a pre-hook to intervene on what goes into a module, and a forward hook to intervene on what comes out of it. Then inspect the architecture to find the module boundary at which the quantity of interest is accessible.

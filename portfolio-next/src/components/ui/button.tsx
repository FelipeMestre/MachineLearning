import { Button as ButtonPrimitive } from "@base-ui/react/button"
import { cva, type VariantProps } from "class-variance-authority"
import { cn } from "cn"

// The site's two actions. Focus uses the global :focus-visible outline, so it matches links and tabs.
// `buttonVariants()` also styles a plain <a>, which keeps link buttons out of the client bundle.
const buttonVariants = cva(
  "inline-flex shrink-0 cursor-pointer touch-manipulation items-center justify-center gap-2 rounded-lg border border-transparent text-[0.9375rem] leading-none font-semibold whitespace-nowrap no-underline select-none transition-[background-color,border-color,scale] duration-150 ease-out disabled:cursor-not-allowed disabled:opacity-45 motion-safe:not-disabled:active:scale-[0.96]",
  {
    variants: {
      variant: {
        default: "bg-primary text-primary-foreground hover:bg-primary-hover",
        outline: "border-input bg-transparent text-foreground hover:border-foreground",
      },
      size: {
        default: "min-h-11 px-5",
        sm: "min-h-10 px-3.5 text-sm font-medium",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
)

function Button({
  className,
  variant = "default",
  size = "default",
  ...props
}: ButtonPrimitive.Props & VariantProps<typeof buttonVariants>) {
  return (
    <ButtonPrimitive
      data-slot="button"
      className={cn(buttonVariants({ variant, size, className }))}
      {...props}
    />
  )
}

export { Button, buttonVariants }
